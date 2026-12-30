"""Small numeric policies. Model output never becomes host Python code."""

import ast
import math
import operator
from dataclasses import dataclass

Policy = dict[str, str] | str  # Rule expressions or the source of a full Python module.


class InvalidPolicy(Exception):
    """The proposed policy cannot be run under the selected contract."""


@dataclass(frozen=True)
class Output:
    default: str
    low: float
    high: float

    def __post_init__(self):
        if (
            not math.isfinite(self.low)
            or not math.isfinite(self.high)
            or self.low > self.high
        ):
            raise ValueError("Invalid action bounds")


def number(value):
    if type(value) not in (int, float) or not -1e100 <= value <= 1e100:
        raise InvalidPolicy("Expected a finite scalar")
    return float(value)


_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Lt: operator.lt,
    ast.Gt: operator.gt,
    ast.LtE: operator.le,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
_FUNCTIONS = {"min": min, "max": max, "abs": abs}


def expression(source, inputs):
    """Construct closures only for supported nodes. Even dead branches are checked."""
    if type(source) is not str or len(source) > 400:
        raise InvalidPolicy("Each rule must be a short expression")
    try:
        tree = ast.parse(source.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        raise InvalidPolicy("Invalid expression syntax") from None
    if sum(1 for _ in ast.walk(tree)) > 96:
        raise InvalidPolicy("Rule is too complex")

    def build(node):
        match node:
            case ast.Constant(value=value):
                constant = number(value)
                return lambda obs: constant
            case ast.Name(id=name) if name in inputs:
                return operator.itemgetter(name)
            case ast.UnaryOp(op=ast.USub(), operand=part):
                term = build(part)
                return lambda obs: -term(obs)
            case (
                ast.BinOp(left=a, op=op, right=b)
                | ast.Compare(left=a, ops=[op], comparators=[b])
            ) if type(op) in _BINARY:
                fn, left, right = _BINARY[type(op)], build(a), build(b)

                def compute(obs):
                    value = fn(left(obs), right(obs))
                    return value if type(value) is bool else number(value)

                return compute
            case ast.IfExp(test=test, body=yes, orelse=no):
                cond, then, otherwise = build(test), build(yes), build(no)
                return lambda obs: then(obs) if cond(obs) else otherwise(obs)
            case ast.Call(func=ast.Name(id=name), args=args, keywords=[]) if (
                name in _FUNCTIONS
            ):
                if len(args) != (1 if name == "abs" else 2):
                    raise InvalidPolicy("Wrong number of function arguments")
                terms = [build(x) for x in args]
                return lambda obs: _FUNCTIONS[name](*(term(obs) for term in terms))
            case _:
                raise InvalidPolicy("Unknown input or unsupported syntax")

    return build(tree.body)


def rules(task, changes):
    if not isinstance(changes, dict) or changes.keys() - task.outputs.keys():
        raise InvalidPolicy("Unknown output in policy")
    funcs = {
        k: expression(changes.get(k, spec.default), task.inputs)
        for k, spec in task.outputs.items()
    }

    def act(obs):
        try:
            return {k: fn(obs) for k, fn in funcs.items()}
        except ArithmeticError:
            raise InvalidPolicy("Arithmetic error in rule") from None

    return act


def checked(task, act):
    def step(**values):
        if values.keys() != set(task.inputs):
            raise ValueError("Task supplied unexpected observation fields")
        out = act({k: number(v) for k, v in values.items()})
        if not isinstance(out, dict) or out.keys() != task.outputs.keys():
            raise InvalidPolicy("Expected exactly the declared action fields")
        result = {k: number(v) for k, v in out.items()}
        for k, v in result.items():
            spec = task.outputs[k]
            if not spec.low <= v <= spec.high:
                raise InvalidPolicy(f"{k} outside [{spec.low}, {spec.high}]")
        return result

    return step
