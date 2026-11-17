# Minimal layout made by two-token learned-absolute prefill plus one cached step.
# CPU succeeds. CUDA is expected to reject the final raw matmul at current HEAD.
fn main() -> unit:
    let cached = transpose(reshape(tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]), 1, 2, 2, 2), 1, 2)
    let next = transpose(reshape(tensor([[9.0, 10.0, 11.0, 12.0]]), 1, 1, 2, 2), 1, 2)
    let query = transpose(reshape(tensor([[1.0, 2.0, 3.0, 4.0]]), 1, 1, 2, 2), 1, 2)
    let keys = concat(cached, next, 2)
    let scores = query @ transpose(keys, 2, 3)
    assert(item(mse(scores, tensor([[[[5.0, 17.0, 29.0]], [[25.0, 53.0, 81.0]]]]))) == 0.0)
    print(scores)
