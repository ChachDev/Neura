fn main() -> unit:
    let xs = [1, 2, 3]
    var total = 0
    for i in range(3):
        total = total + xs[i]
    assert(total == 6)
    print("ok")
