"""Executable design probe, not a Neura parser, runtime, or backend benchmark.

Run with Python 3.10+: python research/contract_probe.py
Only the standard library is used. The finite search checks a deliberately
small shape abstraction against independent concrete operation semantics.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class Broadcast:
    left: object
    right: object


@dataclass(frozen=True)
class Decision:
    status: str
    shape: tuple = ()
    guards: tuple = ()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def bind_unknowns(left, right):
    """Every '*' occurrence is fresh; named dimensions share an environment."""
    next_unknown = itertools.count()

    def bind(shape):
        return tuple(f"?{next(next_unknown)}" if d == "*" else d for d in shape)

    return bind(left), bind(right)


def infer(operation, left, right):
    """Conservative abstract rules. No symbolic arithmetic or constraint solver."""
    if operation == "matmul":
        if len(left) != 2 or len(right) != 2:
            return Decision("rejected")
        a, b = left[1], right[0]
        if a == b:
            return Decision("proven", (left[0], right[1]))
        if isinstance(a, int) and isinstance(b, int):
            return Decision("rejected")
        return Decision("guarded", (left[0], right[1]), (("eq", a, b),))
    if operation != "broadcast":
        raise ValueError(operation)
    rank = max(len(left), len(right))
    a_shape = (1,) * (rank - len(left)) + left
    b_shape = (1,) * (rank - len(right)) + right
    output, guards = [], []
    for a, b in zip(a_shape, b_shape):
        if a == b:
            output.append(a)
        elif a == 1:
            output.append(b)
        elif b == 1:
            output.append(a)
        elif isinstance(a, int) and isinstance(b, int):
            return Decision("rejected")
        else:
            output.append(Broadcast(a, b))
            guards.append(("broadcast", a, b))
    return Decision("guarded" if guards else "proven", tuple(output), tuple(guards))


def dimension_value(expression, bindings):
    if isinstance(expression, int):
        return expression
    if isinstance(expression, str):
        return bindings[expression]
    a = dimension_value(expression.left, bindings)
    b = dimension_value(expression.right, bindings)
    if a == 1:
        return b
    if b == 1 or a == b:
        return a
    raise ValueError("incompatible broadcast dimension")


def concrete_shape(operation, left, right):
    """Concrete oracle uses operand dimensions directly, not abstract decisions."""
    if operation == "matmul":
        if len(left) != 2 or len(right) != 2 or left[1] != right[0]:
            return None
        return left[0], right[1]
    result = []
    for offset in range(1, max(len(left), len(right)) + 1):
        a = left[-offset] if offset <= len(left) else 1
        b = right[-offset] if offset <= len(right) else 1
        permitted = {a, b} - {1}
        if len(permitted) > 1:
            return None
        result.append(next(iter(permitted)) if permitted else 1)
    return tuple(reversed(result))


def guards_pass(guards, bindings):
    for kind, a, b in guards:
        x, y = dimension_value(a, bindings), dimension_value(b, bindings)
        if kind == "eq" and x != y:
            return False
        if kind == "broadcast" and x != y and x != 1 and y != 1:
            return False
    return True


def verify_shapes():
    atoms, domain = (0, 1, 2, "B", "C", "*"), (0, 1, 2, 3)
    shapes = [tuple(s) for rank in range(3) for s in itertools.product(atoms, repeat=rank)]
    counts = {"abstract_cases": 0, "concrete_instantiations": 0,
              "proven": 0, "guarded": 0, "rejected": 0}
    for operation in ("broadcast", "matmul"):
        for raw_left, raw_right in itertools.product(shapes, repeat=2):
            left, right = bind_unknowns(raw_left, raw_right)
            decision = infer(operation, left, right)
            counts["abstract_cases"] += 1
            counts[decision.status] += 1
            names = sorted({d for d in left + right if isinstance(d, str)})
            for values in itertools.product(domain, repeat=len(names)):
                bindings = dict(zip(names, values))
                concrete_left = tuple(dimension_value(d, bindings) for d in left)
                concrete_right = tuple(dimension_value(d, bindings) for d in right)
                expected = concrete_shape(operation, concrete_left, concrete_right)
                counts["concrete_instantiations"] += 1
                context = f"{operation}: {left}, {right}, {bindings}"
                if decision.status == "rejected":
                    require(expected is None, f"false rejection: {context}")
                    continue
                accepted = guards_pass(decision.guards, bindings)
                require(accepted == (expected is not None), f"unsound guards: {context}")
                if accepted:
                    actual = tuple(dimension_value(d, bindings) for d in decision.shape)
                    require(actual == expected, f"incorrect result shape: {context}")
    # Regressions for independent unknowns and the zero/singleton edge case.
    left, right = bind_unknowns((2, "*"), ("*", 3))
    require(infer("matmul", left, right).status == "guarded", "unknowns were unified")
    require(concrete_shape("broadcast", (0,), (1,)) == (0,), "zero was replaced by max")
    require(infer("matmul", ("B", 2), (2, "B")).status == "proven", "symbol lost")
    return {**counts, "dimension_domain": list(domain), "maximum_rank": 2,
            "status": "passed", "scope": "finite abstraction exploration, not a proof"}


def central_difference(function, values, epsilon=1e-6):
    result = []
    for i in range(len(values)):
        plus, minus = list(values), list(values)
        plus[i] += epsilon
        minus[i] -= epsilon
        result.append((function(plus) - function(minus)) / (2 * epsilon))
    return result


def compare_gradient(name, function, values, expected):
    numeric = central_difference(function, values)
    require(len(expected) == len(numeric), f"gradient length mismatch: {name}")
    errors = [abs(a - b) for a, b in zip(expected, numeric)]
    for a, b in zip(expected, numeric):
        require(math.isfinite(a) and math.isfinite(b), f"nonfinite gradient: {name}")
        require(abs(a - b) <= 5e-7 + 1e-5 * max(abs(a), abs(b)), f"gradient mismatch: {name}")
    return {"name": name, "parameters": len(values), "max_absolute_error": max(errors),
            "status": "passed"}


def verify_gradients():
    results = []
    results.append(compare_gradient("shared_scalar_paths", lambda p: p[0] ** 2 + p[0],
                                    [1.25], [3.5]))
    x = [[0.2, -0.3, 0.7], [1.1, 0.5, -0.8]]
    bias = [0.1, -0.2, 0.3]
    def broadcast_loss(p):
        return sum((row[j] + p[j]) ** 2 for row in x for j in range(3)) / 6
    expected = [sum(2 * (row[j] + bias[j]) for row in x) / 6 for j in range(3)]
    results.append(compare_gradient("broadcast_bias_reduction", broadcast_loss, bias, expected))
    def crossed_broadcast_loss(p):
        return sum((a + b) ** 2 for a in p[:2] for b in p[2:]) / 6
    params = [0.2, -0.7, 0.1, 0.4, -0.3]
    expected = [sum(2 * (a + b) for b in params[2:]) / 6 for a in params[:2]]
    expected += [sum(2 * (a + b) for a in params[:2]) / 6 for b in params[2:]]
    results.append(compare_gradient("crossed_broadcast_reductions", crossed_broadcast_loss,
                                    params, expected))
    matrix = [[0.2, -0.4], [0.7, 0.3]]
    target = [[0.1, 0.2], [-0.1, 0.4]]
    weights = [0.5, -0.2, 0.3, 0.1]
    def matrix_loss(p):
        return sum((sum(matrix[i][k] * p[k * 2 + j] for k in range(2)) - target[i][j]) ** 2
                   for i in range(2) for j in range(2)) / 4
    residual = [[sum(matrix[i][k] * weights[k * 2 + j] for k in range(2)) - target[i][j]
                 for j in range(2)] for i in range(2)]
    expected = [sum(matrix[i][k] * residual[i][j] for i in range(2)) / 2
                for k in range(2) for j in range(2)]
    results.append(compare_gradient("matmul_mse", matrix_loss, weights, expected))
    def disconnected_loss(p):
        return p[0] * p[0]
    results.append(compare_gradient("disconnected_parameter", disconnected_loss,
                                    [0.4, 3.0], [0.8, 0.0]))
    return {"status": "passed", "arithmetic": "Python float (binary64 on this host)",
            "method": "analytic formulas versus central finite differences",
            "epsilon": 1e-6, "atol": 5e-7, "rtol": 1e-5, "cases": results,
            "scope": "reference formulas only; no autodiff engine is exercised"}


def verify_training():
    x = [-1 + 2 * i / 63 for i in range(64)]
    target = [2 * a + 1 for a in x]
    weight, bias = 0.0, 0.0
    def loss(w, b):
        return sum((w * a + b - y) ** 2 for a, y in zip(x, target)) / len(x)
    initial = loss(weight, bias)
    for _ in range(200):
        residuals = [weight * a + bias - y for a, y in zip(x, target)]
        dw = sum(2 * a * r for a, r in zip(x, residuals)) / len(x)
        db = sum(2 * r for r in residuals) / len(x)
        weight, bias = weight - 0.1 * dw, bias - 0.1 * db
    final = loss(weight, bias)
    require(final < 1e-8, "reference linear regression failed")
    return {"status": "passed", "samples": 64, "steps": 200, "learning_rate": 0.1,
            "initial_mse": initial, "final_mse": final, "weight": weight, "bias": bias,
            "scope": "analytic SGD reference; not execution of a .nr program"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {"schema_version": 1, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "status": "passed", "python": sys.version.split()[0], "platform": platform.platform(),
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "neura_runtime_tested": False, "candle_backend_tested": False,
              "shapes": verify_shapes(), "gradients": verify_gradients(),
              "training": verify_training()}
    result = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
