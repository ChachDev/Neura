//! Stateless normal sampling, with no backend/global RNG state.
//!
//! SplitMix64 begins at the explicit seed and advances before each mixed word.
//! Per pair: u1=(high53(a)+1)*2^-53 in (0,1], u2=high53(b)*2^-53 in [0,1).
//! Box-Muller emits sqrt(-2*ln(u1))*cos(TAU*u2), then the sine counterpart,
//! rounded individually from native f64 to f32. An odd request drops the last
//! sine; no spare survives the call. Empty tensors draw no words. Values follow
//! row-major order. Native transcendentals do not promise platform-independent bits.

pub(crate) const ALGORITHM: &str = "splitmix64-box-muller-f64-v1";
const SCALE_53: f64 = 1.0 / 9_007_199_254_740_992.0;

fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut word = *state;
    word = (word ^ (word >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    word = (word ^ (word >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    word ^ (word >> 31)
}

pub(crate) fn normal(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed;
    let mut values = Vec::with_capacity(count);
    while values.len() < count {
        let u1 = ((next(&mut state) >> 11) as f64 + 1.0) * SCALE_53;
        let u2 = (next(&mut state) >> 11) as f64 * SCALE_53;
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = std::f64::consts::TAU * u2;
        values.push((radius * angle.cos()) as f32);
        if values.len() < count {
            values.push((radius * angle.sin()) as f32);
        }
    }
    values
}

/// Streams the versioned normal sequence as little-endian f32 bytes. This keeps
/// host staging bounded during large device-resident parameter initialization.
pub(crate) struct NormalReader {
    state: u64,
    remaining: usize,
    spare: Option<f32>,
    pending: [u8; 4],
    offset: usize,
}
impl NormalReader {
    pub(crate) fn new(seed: u64, count: usize) -> Self {
        Self {
            state: seed,
            remaining: count,
            spare: None,
            pending: [0; 4],
            offset: 4,
        }
    }
    fn sample(&mut self) -> f32 {
        if let Some(value) = self.spare.take() {
            return value;
        }
        let u1 = ((next(&mut self.state) >> 11) as f64 + 1.0) * SCALE_53;
        let u2 = (next(&mut self.state) >> 11) as f64 * SCALE_53;
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = std::f64::consts::TAU * u2;
        self.spare = Some((radius * angle.sin()) as f32);
        (radius * angle.cos()) as f32
    }
}
impl std::io::Read for NormalReader {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let mut written = 0;
        while written < buffer.len() {
            if self.offset == 4 {
                if self.remaining == 0 {
                    break;
                }
                self.pending = self.sample().to_le_bytes();
                self.remaining -= 1;
                self.offset = 0;
            }
            let count = (buffer.len() - written).min(4 - self.offset);
            buffer[written..written + count]
                .copy_from_slice(&self.pending[self.offset..self.offset + count]);
            self.offset += count;
            written += count;
        }
        Ok(written)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix_words_are_fixed_independently_of_normal_sampling() {
        let mut state = 0;
        assert_eq!(next(&mut state), 0xe220_a839_7b1d_cdaf);
        assert_eq!(next(&mut state), 0x6e78_9e6a_a1b9_65f4);
        assert_eq!(next(&mut state), 0x06c4_5d18_8009_454f);
    }

    #[test]
    fn odd_and_empty_requests_have_no_hidden_spare_state() {
        assert!(normal(42, 0).is_empty());
        assert_eq!(normal(42, 3), normal(42, 4)[..3]);
        assert_eq!(normal(42, 4), normal(42, 4));
        assert_ne!(normal(42, 4), normal(43, 4));
        assert!(normal(i64::MAX as u64, 1000).iter().all(|v| v.is_finite()));
    }

    #[test]
    fn normal_samples_match_independent_f64_box_muller_vectors() {
        let expected = [
            -0.452_757_75,
            0.207_766_04,
            2.650_606,
            -0.490_422_82,
            -0.988_604_1,
            1.872_101_4,
        ];
        for (actual, expected) in normal(0, 6).iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }
}

#[cfg(test)]
mod streaming_tests {
    use super::*;
    use std::io::Read;
    #[test]
    fn streaming_is_identical_for_unaligned_chunk_sizes() {
        for count in [0, 1, 2, 3, 17, 1025] {
            for chunk in [1, 3, 4, 7, 4096] {
                let mut reader = NormalReader::new(42, count);
                let mut bytes = Vec::new();
                let mut buffer = vec![0; chunk];
                loop {
                    let n = reader.read(&mut buffer).unwrap();
                    if n == 0 {
                        break;
                    }
                    bytes.extend_from_slice(&buffer[..n]);
                }
                let expected = normal(42, count)
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect::<Vec<_>>();
                assert_eq!(bytes, expected);
            }
        }
    }
}
