use super::*;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
};

// Text permutation has no persistent RNG or influence on randn's versioned stream.
fn token_random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut word = *state;
    word = (word ^ (word >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    word = (word ^ (word >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    word ^ (word >> 31)
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Version 1 permutation: an affine bijection modulo the sequence count.
/// No corpus-sized permutation table or global RNG is required.
fn shuffled(index: u64, count: u64, seed: i64) -> u64 {
    if count <= 1 {
        return 0;
    }
    let mut state = seed as u64;
    let mut multiplier = token_random(&mut state) % count;
    while gcd(multiplier, count) != 1 {
        multiplier = (multiplier + 1) % count;
    }
    let offset = token_random(&mut state) % count;
    ((u128::from(multiplier) * u128::from(index) + u128::from(offset)) % u128::from(count)) as u64
}

impl Interpreter<'_, '_> {
    pub(super) fn text_builtin(
        &mut self,
        name: &str,
        args: &[Value],
        span: Span,
    ) -> Result<Value, Diagnostic> {
        if self.in_grad {
            return Err(self.error(
                span,
                "NR-GRAD-109",
                "Tokenization and text input must run outside value_and_grad",
            ));
        }
        self.arity(name, args, if name == "token_batch" { 5 } else { 1 }, span)?;
        if name == "tokenize" {
            let Value::Str(text) = &args[0] else {
                return Err(self.type_error(span, "str text", &args[0]));
            };
            self.integer_allocation(&[text.len()], span)?;
            if !self.device.is_cpu() {
                self.integer_allocation(&[text.len()], span)?;
            }
            self.charge_steps(text.len() as u64, span)?;
            let values = text.bytes().map(i64::from).collect::<Vec<_>>();
            return Ok(Value::Tensor(self.backend(
                span,
                Tensor::from_vec(values, text.len(), &self.device),
            )?));
        }
        if name == "decode_tokens" {
            let Value::Tensor(ids) = &args[0] else {
                return Err(self.type_error(span, "rank-one Tensor[i64]", &args[0]));
            };
            if ids.dtype() != DType::I64 || ids.rank() != 1 {
                return Err(self.type_error(span, "rank-one Tensor[i64]", &args[0]));
            }
            self.resident(ids, span)?;
            self.integer_allocation(ids.dims(), span)?;
            if !self.device.is_cpu() {
                self.integer_allocation(ids.dims(), span)?;
            }
            self.charge_steps(ids.elem_count() as u64, span)?;
            let ids = self.backend(span, ids.to_vec1::<i64>())?;
            let bytes = ids
                .into_iter()
                .filter(|v| *v != 256)
                .map(|v| {
                    u8::try_from(v).map_err(|_| {
                        self.error(span, "NR-TEXT-001", "Byte tokenizer IDs must be 0..256")
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            return String::from_utf8(bytes)
                .map(|text| Value::Str(text.into()))
                .map_err(|e| {
                    self.error(
                        span,
                        "NR-TEXT-001",
                        format!("Token sequence is not complete UTF-8: {e}"),
                    )
                });
        }
        let Value::Str(path) = &args[0] else {
            return Err(self.type_error(span, "str corpus path", &args[0]));
        };
        let path = self.resolve_path(path, span);
        let io_error = |e: std::io::Error| {
            self.error(
                span,
                "NR-TEXT-001",
                format!("Text input {}: {e}", path.display()),
            )
        };
        let mut file = File::open(&path).map_err(io_error)?;
        let metadata = file.metadata().map_err(io_error)?;
        if !metadata.is_file() || metadata.len() > i64::MAX as u64 {
            return Err(self.error(
                span,
                "NR-TEXT-001",
                "Text corpus must be a regular file with an i64 byte length",
            ));
        }
        if name == "token_count" {
            return Ok(Value::Int(metadata.len() as i64));
        }
        let dimensions = self.dims_args(&args[1..3], span)?;
        let (sequence, batch) = (dimensions[0], dimensions[1]);
        if sequence == 0 || batch == 0 || batch > 65536 {
            return Err(self.error(
                span,
                "NR-TEXT-001",
                "token_batch requires positive sequence and batch size (batch <= 65536)",
            ));
        }
        let (Value::Int(seed), Value::Int(cursor)) = (&args[3], &args[4]) else {
            return Err(self.error(
                span,
                "NR-TEXT-001",
                "token_batch seed and cursor must be i64",
            ));
        };
        if *cursor < 0 || metadata.len() < 2 {
            return Err(self.error(
                span,
                "NR-TEXT-001",
                "token_batch needs a nonnegative cursor and at least two corpus bytes",
            ));
        }
        let count = (metadata.len() - 1).div_ceil(sequence as u64);
        if *cursor as u64 >= count {
            return Err(self.error(
                span,
                "NR-TEXT-001",
                "token_batch cursor is at the end of this epoch",
            ));
        }
        let elements = self.integer_allocation(&[batch, sequence], span)?;
        self.integer_allocation(&[batch, sequence], span)?;
        if !self.device.is_cpu() {
            self.integer_allocation(&[batch, sequence], span)?;
            self.integer_allocation(&[batch, sequence], span)?;
        }
        self.allocation(&[sequence + 1], span)?;
        self.charge_steps((elements as u64).saturating_mul(2), span)?;
        let mut input = vec![256i64; elements];
        let mut labels = vec![-1i64; elements];
        let mut buffer = vec![0u8; sequence + 1];
        let used = (count - *cursor as u64).min(batch as u64);
        for row in 0..used as usize {
            let sample = shuffled(*cursor as u64 + row as u64, count, *seed);
            let offset = sample * sequence as u64;
            let bytes = (metadata.len() - offset).min(sequence as u64 + 1) as usize;
            let io_error = |e: std::io::Error| {
                self.error(span, "NR-TEXT-001", format!("Cannot read token batch: {e}"))
            };
            file.seek(SeekFrom::Start(offset)).map_err(io_error)?;
            file.read_exact(&mut buffer[..bytes]).map_err(io_error)?;
            for col in 0..bytes - 1 {
                input[row * sequence + col] = i64::from(buffer[col]);
                labels[row * sequence + col] = i64::from(buffer[col + 1]);
            }
        }
        let after = file
            .metadata()
            .map_err(|e| self.error(span, "NR-TEXT-001", e.to_string()))?;
        if after.len() != metadata.len() || after.modified().ok() != metadata.modified().ok() {
            return Err(self.error(
                span,
                "NR-TEXT-001",
                "Corpus changed while reading a token batch",
            ));
        }
        Ok(Value::Tuple(
            vec![
                Value::Tensor(self.backend(
                    span,
                    Tensor::from_vec(input, (batch, sequence), &self.device),
                )?),
                Value::Tensor(self.backend(
                    span,
                    Tensor::from_vec(labels, (batch, sequence), &self.device),
                )?),
                Value::Int(*cursor + used as i64),
            ]
            .into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn permutation_visits_every_sample_once() {
        for count in [1, 2, 3, 16, 31, 1024] {
            for seed in [0, 42, -7] {
                let actual = (0..count)
                    .map(|i| shuffled(i, count, seed))
                    .collect::<HashSet<_>>();
                assert_eq!(actual.len(), count as usize);
                assert!(actual.iter().all(|i| *i < count));
            }
        }
    }
}
