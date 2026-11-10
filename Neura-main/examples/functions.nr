fn square(x: i64) -> i64:
    return x * x

fn main() -> unit:
    var total = 0
    for i in range(6):
        total = total + square(i)
    assert(total == 55)
    if total > 50:
        print("sum of squares:", total)
    else:
        print("unexpected result")

