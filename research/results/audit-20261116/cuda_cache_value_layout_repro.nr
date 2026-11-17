# Minimal cached V layout; also relevant when RoPE materializes only Q/K.
# CPU succeeds. CUDA is expected to reject the raw probabilities @ values.
fn main() -> unit:
    let cached = transpose(reshape(tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]), 1, 2, 2, 2), 1, 2)
    let next = transpose(reshape(tensor([[9.0, 10.0, 11.0, 12.0]]), 1, 1, 2, 2), 1, 2)
    let values = concat(cached, next, 2)
    let probabilities = tensor([[[[0.25, 0.25, 0.5]], [[0.25, 0.25, 0.5]]]])
    let attended = probabilities @ values
    assert(item(mse(attended, tensor([[[[6.0, 7.0]], [[8.0, 9.0]]]]))) == 0.0)
    print(attended)
