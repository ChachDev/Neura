//! Deterministic epoch order with a bounded legacy path and a stateless path.
//! The serialized strategy is part of project identity. Never change the v1
//! constants, rounds or domain construction: saved cursors depend on them.
use super::Result;
use serde::{Deserialize, Serialize};

const MAX_LEGACY_WINDOWS: usize = 1_000_000;
const MAX_STATELESS_WINDOWS: usize = 1_000_000_000;
const MAX_CYCLE_STEPS: u32 = 4096;
const EPOCH_STRIDE: u64 = 0xD134_2543_DE82_EF95;
const STATELESS_DOMAIN: u64 = 0xD6E8_FEB8_6659_FD93;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Shuffle {
    #[default]
    FisherYates,
    StatelessV1,
}
impl Shuffle {
    pub(super) fn is_default(&self) -> bool {
        *self == Self::FisherYates
    }
    /// Validate before source/destination creation or permutation allocation.
    pub(super) fn validate_count(&self, count: usize) -> Result<()> {
        if count == 0 {
            return Err("Cannot shuffle an empty training split".into());
        }
        let limit = match self {
            Self::FisherYates => MAX_LEGACY_WINDOWS,
            Self::StatelessV1 => MAX_STATELESS_WINDOWS,
        };
        if count > limit {
            return Err(match self {
                Self::FisherYates => "Fisher-Yates shuffle supports at most 1000000 windows; select --shuffle stateless for a larger corpus".into(),
                Self::StatelessV1 => "Stateless shuffle exceeds the 1000000000-window safety ceiling".into(),
            });
        }
        Ok(())
    }
}

#[derive(Debug)]
enum Order {
    FisherYates(Vec<usize>),
    StatelessV1 { half_bits: u32, keys: [u64; 8] },
}

#[derive(Debug)]
pub(super) struct WindowOrder {
    count: usize,
    order: Order,
}
impl WindowOrder {
    pub(super) fn new(count: usize, seed: u64, epoch: u64, strategy: Shuffle) -> Result<Self> {
        strategy.validate_count(count)?;
        let mut state = seed.wrapping_add(epoch.wrapping_mul(EPOCH_STRIDE));
        let order = match strategy {
            Shuffle::FisherYates => {
                // Exactly the historical SplitMix64/Fisher-Yates draw sequence.
                let mut order = (0..count).collect::<Vec<_>>();
                for i in (1..count).rev() {
                    let j = (random(&mut state) % (i as u64 + 1)) as usize;
                    order.swap(i, j);
                }
                Order::FisherYates(order)
            }
            Shuffle::StatelessV1 => {
                // Smallest power-of-four domain containing [0,count), hence
                // less than four times count. Equal halves make every round a
                // bijection. Cycle walking restricts that bijection to count.
                let bits = usize::BITS - (count - 1).leading_zeros();
                let half_bits = bits.div_ceil(2);
                state ^= STATELESS_DOMAIN;
                let mut keys = [0; 8];
                for key in &mut keys {
                    *key = random(&mut state);
                }
                Order::StatelessV1 { half_bits, keys }
            }
        };
        Ok(Self { count, order })
    }
    pub(super) fn len(&self) -> usize {
        self.count
    }
    pub(super) fn get(&self, index: usize) -> Result<usize> {
        self.get_with_work_limit(index, MAX_CYCLE_STEPS)
    }
    fn get_with_work_limit(&self, index: usize, max_steps: u32) -> Result<usize> {
        if index >= self.count {
            return Err("Shuffle cursor is outside the training split".into());
        }
        match &self.order {
            Order::FisherYates(order) => Ok(order[index]),
            Order::StatelessV1 { half_bits, keys } => {
                let mut candidate = index as u64;
                for _ in 0..max_steps {
                    candidate = feistel(candidate, *half_bits, keys);
                    if candidate < self.count as u64 {
                        return Ok(candidate as usize);
                    }
                }
                Err(
                    "Stateless shuffle cycle-walking work limit exceeded; no window was selected"
                        .into(),
                )
            }
        }
    }
}

fn mix(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}
fn random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    mix(*state)
}
fn feistel(value: u64, half_bits: u32, keys: &[u64; 8]) -> u64 {
    let mask = (1u64 << half_bits) - 1;
    let mut left = value >> half_bits;
    let mut right = value & mask;
    for key in keys {
        (left, right) = (right, left ^ (mix(right ^ key) & mask));
    }
    (left << half_bits) | right
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect(order: &WindowOrder) -> Vec<usize> {
        (0..order.len()).map(|i| order.get(i).unwrap()).collect()
    }

    #[test]
    fn serialized_strategy_and_legacy_golden_order_stay_compatible() {
        assert!(Shuffle::default().is_default());
        assert_eq!(
            serde_json::to_string(&Shuffle::FisherYates).unwrap(),
            "\"fisher_yates\""
        );
        assert_eq!(
            serde_json::to_string(&Shuffle::StatelessV1).unwrap(),
            "\"stateless_v1\""
        );
        let order = WindowOrder::new(10, 42, 3, Shuffle::FisherYates).unwrap();
        assert_eq!(collect(&order), vec![8, 0, 2, 3, 6, 7, 9, 1, 5, 4]);
        assert!(
            Shuffle::FisherYates
                .validate_count(MAX_LEGACY_WINDOWS + 1)
                .is_err()
        );
        assert!(WindowOrder::new(MAX_LEGACY_WINDOWS + 1, 0, 0, Shuffle::FisherYates).is_err());
    }

    #[test]
    fn stateless_non_power_of_two_golden_and_small_domains_are_bijective() {
        let order = WindowOrder::new(17, 42, 3, Shuffle::StatelessV1).unwrap();
        assert_eq!(
            collect(&order),
            vec![8, 10, 1, 6, 14, 15, 12, 2, 11, 7, 13, 16, 9, 4, 5, 3, 0]
        );
        for count in 1..=300 {
            for seed in [0, 42, u64::MAX] {
                let order = WindowOrder::new(count, seed, u64::MAX, Shuffle::StatelessV1).unwrap();
                let mut values = collect(&order);
                values.sort_unstable();
                assert_eq!(values, (0..count).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn resumed_access_replays_exactly_and_epochs_and_seeds_change_order() {
        for strategy in [Shuffle::FisherYates, Shuffle::StatelessV1] {
            let first = WindowOrder::new(257, 42, 7, strategy).unwrap();
            let resumed = WindowOrder::new(257, 42, 7, strategy).unwrap();
            let next_epoch = WindowOrder::new(257, 42, 8, strategy).unwrap();
            let next_seed = WindowOrder::new(257, 43, 7, strategy).unwrap();
            for index in [256, 0, 91, 92, 17, 91] {
                assert_eq!(first.get(index).unwrap(), resumed.get(index).unwrap());
            }
            assert_ne!(collect(&first), collect(&next_epoch));
            assert_ne!(collect(&first), collect(&next_seed));
            assert!(first.get(257).is_err());
        }
    }

    #[test]
    fn billion_window_order_has_bounded_metadata_and_bounded_lookup_work() {
        let order = WindowOrder::new(MAX_STATELESS_WINDOWS, 42, 123, Shuffle::StatelessV1).unwrap();
        assert!(matches!(order.order, Order::StatelessV1 { .. }));
        assert!(std::mem::size_of_val(&order) <= 128);
        let mut sample = (0..1024)
            .map(|i| order.get(i * 976_537).unwrap())
            .collect::<Vec<_>>();
        sample.sort_unstable();
        sample.dedup();
        assert_eq!(sample.len(), 1024);
        assert!(order.get_with_work_limit(0, 0).is_err());
        assert!(WindowOrder::new(0, 0, 0, Shuffle::StatelessV1).is_err());
        assert!(WindowOrder::new(MAX_STATELESS_WINDOWS + 1, 0, 0, Shuffle::StatelessV1).is_err());
        let small = WindowOrder::new(17, 42, 3, Shuffle::StatelessV1).unwrap();
        assert!((0..17).any(|i| small.get_with_work_limit(i, 1).is_err()));
    }
}
