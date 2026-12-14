"""EdgeThink Verified Solver: minimal bounded computational tool-assisted reasoning harness.

Implements a strict, allowlisted computational tool interface (NOT arbitrary unguarded model Python):
- ``arithmetic``: AST-allowlisted numerical expression evaluator (bounded exponents/length, no attribute/dunder access)
- ``unit_conversion``: deterministic dimensional conversions across SI, chemistry, physics, and energy units
- ``solve_equation``: bounded linear, quadratic, polynomial, and linear-system solver (SymPy + stdlib fallback)
- ``matrix_ops``: bounded matrix operations (det, inverse, multiply, transpose, trace, solve_linear; max dim 16x16)
- ``statistics``: bounded summary statistics, correlation, and ordinary least squares (max len 10,000)

Security & Evaluation Contracts:
- Hidden reference answers and graders live strictly OUTSIDE the tool interface; tools never see gold answers.
- Zero external teacher/API calls during evaluation.
- Baseten Linux Sandbox adapter executes ONLY a fixed trusted dispatch script with validated JSON stdin
  (never arbitrary model code) and explicitly records ``network_isolated: false`` per preflight findings.
- Full matched evaluation runner & metrics calculator comparing tool-assisted runs against matched no-tool baselines.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import math
import operator
import re
import statistics as _stats
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

# ---------------------------------------------------------------------------
# Bounds, pricing, and schemas
# ---------------------------------------------------------------------------

DEFAULT_BOUNDS: dict[str, Any] = {
    "max_tool_calls_per_task": 4,
    "per_call_timeout_seconds": 5.0,
    "max_input_chars": 2000,
    "max_output_chars": 2000,
    "max_total_generated_tokens": 8192,
    "max_matrix_dim": 16,
    "max_vector_len": 10000,
    "max_exponent_abs": 1000.0,
}

# Verified pricing from baseten.co/pricing (2026-12-08) and HF RTX PRO 6000 ($2.75/h).
BASETEN_SANDBOX_USD_PER_VCPU_HOUR = 0.0655
BASETEN_SANDBOX_USD_PER_GIB_HOUR = 0.0211
HF_RTX_PRO_6000_USD_PER_HOUR = 2.75

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "arithmetic": {
        "name": "arithmetic",
        "description": (
            "Evaluate a single bounded numerical expression with standard math functions "
            "(NO variable assignments, newlines, semicolons, or print statements). "
            "Angles in sin/cos/tan are in RADIANS; use pi/180 or sind/cosd/tand for degrees."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "expression": {
                    "type": "STRING",
                    "description": (
                        "Single arithmetic expression, e.g. 'exp(15000/(8.314*298))' or 'cosd(60)'. "
                        "No assignments/statements; sin/cos/tan take radians, sind/cosd/tand take degrees."
                    ),
                }
            },
            "required": ["expression"],
        },
    },
    "unit_conversion": {
        "name": "unit_conversion",
        "description": "Convert a scalar value between compatible physical or chemical units.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "value": {"type": "NUMBER"},
                "from_unit": {"type": "STRING"},
                "to_unit": {"type": "STRING"},
            },
            "required": ["value", "from_unit", "to_unit"],
        },
    },
    "solve_equation": {
        "name": "solve_equation",
        "description": "Solve a bounded linear/quadratic/polynomial equation or linear system Ax=b.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "kind": {"type": "STRING", "enum": ["quadratic", "linear_system", "polynomial_expr"]},
                "coefficients": {"type": "ARRAY"},
                "matrix_a": {"type": "ARRAY"},
                "vector_b": {"type": "ARRAY"},
                "equation": {"type": "STRING"},
                "variable": {"type": "STRING"},
            },
            "required": ["kind"],
        },
    },
    "matrix_ops": {
        "name": "matrix_ops",
        "description": "Perform bounded matrix algebra (det, inverse, multiply, transpose, trace, solve_linear; max 16x16).",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "op": {"type": "STRING", "enum": ["det", "inverse", "multiply", "transpose", "trace", "solve_linear"]},
                "a": {"type": "ARRAY"},
                "b": {"type": "ARRAY"},
            },
            "required": ["op", "a"],
        },
    },
    "statistics": {
        "name": "statistics",
        "description": "Compute summary statistics or Pearson correlation/linear regression on bounded numeric arrays.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "op": {"type": "STRING", "enum": ["summary", "correlation", "linear_regression"]},
                "x": {"type": "ARRAY"},
                "y": {"type": "ARRAY"},
            },
            "required": ["op", "x"],
        },
    },
    "verify_substitution": {
        "name": "verify_substitution",
        "description": (
            "Verify candidate numeric values by substituting them into one or more problem equations or inequalities "
            "(strictly AST-allowlisted expressions; zero arbitrary Python). Useful for blind candidate checking."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "equation": {"type": "STRING"},
                "equations": {"type": "ARRAY"},
                "substitutions": {"type": "OBJECT"},
                "tolerance": {"type": "NUMBER"},
            },
            "required": ["substitutions"],
        },
    },
    "number_theory": {
        "name": "number_theory",
        "description": "Bounded deterministic integer number-theory ops (prime_factorize, totient, mod_pow, mod_inverse, gcd_lcm, crt).",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "op": {"type": "STRING", "enum": ["prime_factorize", "totient", "mod_pow", "mod_inverse", "gcd_lcm", "crt"]},
                "n": {"type": "INTEGER"},
                "a": {"type": "INTEGER"},
                "exp": {"type": "INTEGER"},
                "mod": {"type": "INTEGER"},
                "values": {"type": "ARRAY"},
                "remainders": {"type": "ARRAY"},
                "moduli": {"type": "ARRAY"},
            },
            "required": ["op"],
        },
    },
    "combinatorics": {
        "name": "combinatorics",
        "description": "Bounded deterministic combinatorics and discrete probability (nCr, nPr, factorial, multinomial, derangements, catalan, binomial_prob).",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "op": {"type": "STRING", "enum": ["nCr", "nPr", "factorial", "multinomial", "derangements", "catalan", "binomial_prob"]},
                "n": {"type": "INTEGER"},
                "r": {"type": "INTEGER"},
                "k": {"type": "INTEGER"},
                "p": {"type": "NUMBER"},
                "counts": {"type": "ARRAY"},
            },
            "required": ["op"],
        },
    },
    "poly_calculus": {
        "name": "poly_calculus",
        "description": "Bounded pure-Python polynomial evaluation, differentiation, integration, and verified real-root finding over descending coefficients [c_d, ..., c_0].",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "op": {"type": "STRING", "enum": ["evaluate", "derivative", "integral", "real_roots"]},
                "coefficients": {"type": "ARRAY"},
                "x": {"type": "NUMBER"},
                "order": {"type": "INTEGER"},
                "a": {"type": "NUMBER"},
                "b": {"type": "NUMBER"},
            },
            "required": ["op", "coefficients"],
        },
    },
}

ERROR_CLASSES = frozenset({
    "ok",
    "unknown_tool",
    "schema_error",
    "validation_error",
    "disallowed_operation",
    "budget_exceeded",
    "timeout",
    "runtime_error",
    "sandbox_infra_error",
})


@dataclasses.dataclass(frozen=True)
class ToolCall:
    tool: str
    arguments: dict[str, Any]
    raw_call: str = ""


@dataclasses.dataclass(frozen=True)
class ToolResult:
    ok: bool
    error_class: str
    tool: str
    output: Any = None
    output_text: str = ""
    error_message: str = ""
    elapsed_seconds: float = 0.0
    sandbox_cpu_seconds: float = 0.0
    truncated: bool = False


# ---------------------------------------------------------------------------
# Safe allowlisted operation implementations
# ---------------------------------------------------------------------------

_SAFE_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_SAFE_UNARYOPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "ln": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "sind": lambda x: math.sin(math.radians(x)),
    "cosd": lambda x: math.cos(math.radians(x)),
    "tand": lambda x: math.tan(math.radians(x)),
    "radians": math.radians,
    "degrees": math.degrees,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "floor": math.floor,
    "ceil": math.ceil,
    "round": round,
    "min": min,
    "max": max,
    "factorial": lambda x: float(math.factorial(_checked_factorial_int(x))),
    "comb": lambda n, k: float(math.comb(_checked_int(n, 500), _checked_int(k, 500))),
    "gcd": lambda a, b: float(math.gcd(_checked_int(a, 10**12), _checked_int(b, 10**12))),
}
_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "R": 8.314462618,
    "k_B": 1.380649e-23,
    "h": 6.62607015e-34,
    "N_A": 6.02214076e23,
    "c": 299792458.0,
}


def _checked_factorial_int(val: float) -> int:
    iv = int(val)
    if iv != val or iv < 0 or iv > 170:
        raise ValueError("factorial requires an integer in [0, 170]")
    return iv


def _checked_int(val: float, limit: int) -> int:
    iv = int(val)
    if iv != val or abs(iv) > limit:
        raise ValueError(f"integer argument out of allowed range [-{limit}, {limit}]")
    return iv


class DisallowedOperationError(ValueError):
    """Raised when an input attempts an operation outside the safe allowlist."""


def _eval_safe_expr(
    expression: str,
    *,
    variables: Optional[Mapping[str, float]] = None,
    max_exponent_abs: float = 1000.0,
) -> float:
    """Strictly AST-allowlisted numerical expression evaluator with optional bounded variable bindings."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("expression must be a non-empty string")
    if len(expression) > 512:
        raise ValueError("expression exceeds 512-character limit")
    expr = expression.strip().replace("^", "**")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid syntax: {exc.msg}") from exc

    var_map: dict[str, float] = {}
    if variables is not None:
        if not isinstance(variables, Mapping) or len(variables) > 16:
            raise ValueError("substitutions must be a mapping with at most 16 variables")
        for k, v in variables.items():
            if not isinstance(k, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,15}", k) or k.startswith("_"):
                raise DisallowedOperationError(f"disallowed variable identifier: {k!r}")
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError(f"variable {k!r} must map to a finite number")
            var_map[k] = float(v)

    node_count = 0

    def _walk(node: ast.AST) -> float:
        nonlocal node_count
        node_count += 1
        if node_count > 256:
            raise ValueError("expression AST exceeds 256-node bound")
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise DisallowedOperationError("only numeric constants are allowed")
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id.startswith("_"):
                raise DisallowedOperationError(f"disallowed identifier: {node.id}")
            if node.id in var_map:
                return var_map[node.id]
            if node.id in _SAFE_CONSTS:
                return _SAFE_CONSTS[node.id]
            raise DisallowedOperationError(f"unknown symbol: {node.id}")
        if isinstance(node, ast.UnaryOp):
            fn = _SAFE_UNARYOPS.get(type(node.op))
            if fn is None:
                raise DisallowedOperationError(f"disallowed unary op: {type(node.op).__name__}")
            return float(fn(_walk(node.operand)))
        if isinstance(node, ast.BinOp):
            left = _walk(node.left)
            right = _walk(node.right)
            if isinstance(node.op, ast.Pow):
                if abs(right) > max_exponent_abs:
                    raise ValueError(f"exponent |{right}| exceeds bound {max_exponent_abs}")
                if left < 0 and int(right) != right:
                    raise ValueError("fractional power of negative base is not real")
                res = float(math.pow(left, right))
            else:
                fn = _SAFE_BINOPS.get(type(node.op))
                if fn is None:
                    raise DisallowedOperationError(f"disallowed binary op: {type(node.op).__name__}")
                res = float(fn(left, right))
            if not math.isfinite(res):
                raise ValueError("non-finite arithmetic result")
            return res
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise DisallowedOperationError("only direct allowlisted function calls without kwargs are permitted")
            fn = _SAFE_FUNCS.get(node.func.id)
            if fn is None:
                raise DisallowedOperationError(f"disallowed function: {node.func.id}")
            args = [_walk(arg) for arg in node.args]
            res = float(fn(*args))
            if not math.isfinite(res):
                raise ValueError("non-finite function result")
            return res
        raise DisallowedOperationError(f"disallowed syntax node: {type(node).__name__}")

    result = _walk(tree)
    if not math.isfinite(result):
        raise ValueError("non-finite result")
    return result


def eval_safe_arithmetic(expression: str, *, max_exponent_abs: float = 1000.0) -> float:
    """Strictly AST-allowlisted numerical expression evaluator."""
    return _eval_safe_expr(expression, variables=None, max_exponent_abs=max_exponent_abs)


# Dimensional linear factors to SI base unit per dimension
_LINEAR_UNITS: dict[str, tuple[str, float]] = {
    # length -> m
    "m": ("length", 1.0), "cm": ("length", 1e-2), "mm": ("length", 1e-3),
    "um": ("length", 1e-6), "µm": ("length", 1e-6), "nm": ("length", 1e-9),
    "pm": ("length", 1e-12), "angstrom": ("length", 1e-10), "km": ("length", 1e3),
    "in": ("length", 0.0254), "ft": ("length", 0.3048),
    # mass -> kg
    "kg": ("mass", 1.0), "g": ("mass", 1e-3), "mg": ("mass", 1e-6),
    "ug": ("mass", 1e-9), "µg": ("mass", 1e-9), "lb": ("mass", 0.45359237),
    "amu": ("mass", 1.6605390666e-27),
    # time -> s
    "s": ("time", 1.0), "ms": ("time", 1e-3), "us": ("time", 1e-6),
    "ns": ("time", 1e-9), "min": ("time", 60.0), "h": ("time", 3600.0), "day": ("time", 86400.0),
    # energy -> J
    "J": ("energy", 1.0), "kJ": ("energy", 1e3), "MJ": ("energy", 1e6),
    "cal": ("energy", 4.184), "kcal": ("energy", 4184.0),
    "eV": ("energy", 1.602176634e-19), "meV": ("energy", 1.602176634e-22),
    "ueV": ("energy", 1.602176634e-25), "µeV": ("energy", 1.602176634e-25),
    "keV": ("energy", 1.602176634e-16), "MeV": ("energy", 1.602176634e-13),
    "GeV": ("energy", 1.602176634e-10), "erg": ("energy", 1e-7),
    "Wh": ("energy", 3600.0), "kWh": ("energy", 3.6e6), "BTU": ("energy", 1055.05585262),
    # pressure -> Pa
    "Pa": ("pressure", 1.0), "kPa": ("pressure", 1e3), "MPa": ("pressure", 1e6),
    "bar": ("pressure", 1e5), "mbar": ("pressure", 1e2),
    "atm": ("pressure", 101325.0), "torr": ("pressure", 101325.0 / 760.0), "mmHg": ("pressure", 101325.0 / 760.0),
    # volume -> m^3
    "m3": ("volume", 1.0), "L": ("volume", 1e-3), "mL": ("volume", 1e-6),
    "uL": ("volume", 1e-9), "cm3": ("volume", 1e-6),
    # area -> m^2
    "m2": ("area", 1.0), "cm2": ("area", 1e-4), "mm2": ("area", 1e-6), "km2": ("area", 1e6),
    # molar concentration -> mol/L (M)
    "M": ("molarity", 1.0), "mM": ("molarity", 1e-3), "uM": ("molarity", 1e-6),
    "µM": ("molarity", 1e-6), "nM": ("molarity", 1e-9), "pM": ("molarity", 1e-12),
    # amount -> mol
    "mol": ("amount", 1.0), "mmol": ("amount", 1e-3), "umol": ("amount", 1e-6), "nmol": ("amount", 1e-9),
    # frequency -> Hz
    "Hz": ("frequency", 1.0), "kHz": ("frequency", 1e3), "MHz": ("frequency", 1e6),
    "GHz": ("frequency", 1e9), "THz": ("frequency", 1e12),
    # angle -> rad
    "rad": ("angle", 1.0), "deg": ("angle", math.pi / 180.0),
    # force -> N
    "N": ("force", 1.0), "kN": ("force", 1e3), "mN": ("force", 1e-3),
    "dyn": ("force", 1e-5), "lbf": ("force", 4.4482216152605),
    # power -> W
    "W": ("power", 1.0), "mW": ("power", 1e-3), "kW": ("power", 1e3),
    "MW": ("power", 1e6), "hp": ("power", 745.6998715822702),
    # electric charge -> C
    "C": ("charge", 1.0), "mC": ("charge", 1e-3), "uC": ("charge", 1e-6),
    "nC": ("charge", 1e-9), "e_charge": ("charge", 1.602176634e-19),
    # voltage -> V
    "V": ("voltage", 1.0), "mV": ("voltage", 1e-3), "kV": ("voltage", 1e3),
    # resistance -> ohm
    "ohm": ("resistance", 1.0), "kohm": ("resistance", 1e3), "Mohm": ("resistance", 1e6),
    # capacitance -> F
    "F": ("capacitance", 1.0), "mF": ("capacitance", 1e-3), "uF": ("capacitance", 1e-6),
    "nF": ("capacitance", 1e-9), "pF": ("capacitance", 1e-12),
    # magnetic flux density -> T
    "T": ("magnetic_field", 1.0), "mT": ("magnetic_field", 1e-3), "uT": ("magnetic_field", 1e-6),
    "G": ("magnetic_field", 1e-4),
    # speed -> m/s
    "m/s": ("speed", 1.0), "km/h": ("speed", 1.0 / 3.6), "cm/s": ("speed", 1e-2),
    "mph": ("speed", 0.44704), "c": ("speed", 299792458.0),
}
_TEMP_UNITS = frozenset({"K", "C", "F"})


def convert_units(value: float, from_unit: str, to_unit: str) -> dict[str, Any]:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError("value must be a finite number")
    val = float(value)
    u1, u2 = str(from_unit).strip(), str(to_unit).strip()
    if u1 in _TEMP_UNITS and u2 in _TEMP_UNITS:
        # Convert to Kelvin first
        if u1 == "K":
            k = val
        elif u1 == "C":
            k = val + 273.15
        else:
            k = (val - 32.0) * 5.0 / 9.0 + 273.15
        if u2 == "K":
            out = k
        elif u2 == "C":
            out = k - 273.15
        else:
            out = (k - 273.15) * 9.0 / 5.0 + 32.0
        return {"value": out, "unit": u2, "dimension": "temperature"}
    if u1 not in _LINEAR_UNITS or u2 not in _LINEAR_UNITS:
        raise ValueError(f"unsupported unit conversion: {u1!r} -> {u2!r}")
    dim1, f1 = _LINEAR_UNITS[u1]
    dim2, f2 = _LINEAR_UNITS[u2]
    if dim1 != dim2:
        raise ValueError(f"incompatible dimensions: {u1} ({dim1}) vs {u2} ({dim2})")
    return {"value": val * f1 / f2, "unit": u2, "dimension": dim1}


def _validate_matrix(mat: Any, max_dim: int) -> list[list[float]]:
    if not isinstance(mat, list) or not mat or len(mat) > max_dim:
        raise ValueError(f"matrix must be a non-empty list of at most {max_dim} rows")
    cols = None
    out: list[list[float]] = []
    for row in mat:
        if not isinstance(row, list) or not row or len(row) > max_dim:
            raise ValueError(f"each matrix row must be a non-empty list of at most {max_dim} numbers")
        if cols is None:
            cols = len(row)
        elif len(row) != cols:
            raise ValueError("matrix rows must have equal length")
        parsed: list[float] = []
        for x in row:
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
                raise ValueError("matrix entries must be finite numbers")
            parsed.append(float(x))
        out.append(parsed)
    return out


def _gauss_solve(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(a)
    if any(len(row) != n for row in a) or len(b) != n:
        raise ValueError("linear system requires square n x n matrix A and length-n vector b")
    aug = [list(a[i]) + [float(b[i])] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("singular or ill-conditioned matrix")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        div = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= div
        for r in range(n):
            if r != col and aug[r][col] != 0.0:
                factor = aug[r][col]
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _matrix_det(a: list[list[float]]) -> float:
    n = len(a)
    if any(len(row) != n for row in a):
        raise ValueError("determinant requires a square matrix")
    m = [list(row) for row in a]
    det = 1.0
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            return 0.0
        if pivot != col:
            m[col], m[pivot] = m[pivot], m[col]
            det = -det
        det *= m[col][col]
        for r in range(col + 1, n):
            factor = m[r][col] / m[col][col]
            for j in range(col, n):
                m[r][j] -= factor * m[col][j]
    return det


def _matrix_inverse(a: list[list[float]]) -> list[list[float]]:
    n = len(a)
    if any(len(row) != n for row in a):
        raise ValueError("inverse requires a square matrix")
    cols = [_gauss_solve(a, [1.0 if i == j else 0.0 for i in range(n)]) for j in range(n)]
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def run_matrix_op(args: Mapping[str, Any], *, max_dim: int = 16) -> dict[str, Any]:
    op = str(args.get("op", ""))
    a = _validate_matrix(args.get("a"), max_dim)
    if op == "transpose":
        return {"op": op, "result": [[a[r][c] for r in range(len(a))] for c in range(len(a[0]))]}
    if op == "trace":
        if len(a) != len(a[0]):
            raise ValueError("trace requires a square matrix")
        return {"op": op, "result": sum(a[i][i] for i in range(len(a)))}
    if op == "det":
        return {"op": op, "result": _matrix_det(a)}
    if op == "inverse":
        return {"op": op, "result": _matrix_inverse(a)}
    if op == "multiply":
        b = _validate_matrix(args.get("b"), max_dim)
        if len(a[0]) != len(b):
            raise ValueError(f"incompatible shapes for multiply: ({len(a)},{len(a[0])}) x ({len(b)},{len(b[0])})")
        res = [
            [sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
            for i in range(len(a))
        ]
        return {"op": op, "result": res}
    if op == "solve_linear":
        b_raw = args.get("b")
        if not isinstance(b_raw, list) or len(b_raw) != len(a):
            raise ValueError("solve_linear requires vector b of length matching rows of a")
        b_vec = [float(x) for x in b_raw]
        return {"op": op, "result": _gauss_solve(a, b_vec)}
    raise DisallowedOperationError(f"unsupported matrix op: {op!r}")


def run_solve_equation(args: Mapping[str, Any], *, max_dim: int = 16) -> dict[str, Any]:
    kind = str(args.get("kind", ""))
    if kind == "quadratic":
        coeffs = args.get("coefficients")
        if not isinstance(coeffs, list) or len(coeffs) != 3:
            raise ValueError("quadratic requires coefficients [a, b, c]")
        a, b, c = [float(v) for v in coeffs]
        if abs(a) < 1e-15:
            if abs(b) < 1e-15:
                raise ValueError("degenerate equation 0 = c")
            return {"kind": kind, "real_roots": [-c / b], "discriminant": None}
        disc = b * b - 4.0 * a * c
        if disc < -1e-12:
            re_part = -b / (2.0 * a)
            im_part = math.sqrt(-disc) / (2.0 * a)
            return {
                "kind": kind,
                "discriminant": disc,
                "real_roots": [],
                "complex_roots": [f"{re_part}+{im_part}j", f"{re_part}-{im_part}j"],
            }
        sq = math.sqrt(max(0.0, disc))
        r1 = (-b - sq) / (2.0 * a)
        r2 = (-b + sq) / (2.0 * a)
        return {"kind": kind, "discriminant": disc, "real_roots": sorted([r1, r2])}
    if kind == "linear_system":
        a = _validate_matrix(args.get("matrix_a"), max_dim)
        b_raw = args.get("vector_b")
        if not isinstance(b_raw, list) or len(b_raw) != len(a):
            raise ValueError("linear_system requires vector_b matching matrix_a rows")
        sol = _gauss_solve(a, [float(v) for v in b_raw])
        return {"kind": kind, "solution": sol}
    if kind == "polynomial_expr":
        eq_str = str(args.get("equation", "")).strip()
        var_name = str(args.get("variable", "x")).strip()
        if not eq_str or len(eq_str) > 256 or not re.fullmatch(r"[a-zA-Z]", var_name):
            raise ValueError("polynomial_expr requires equation (<=256 chars) and single-letter variable")
        if any(tok in eq_str for tok in ("__", "import", "exec", "eval", "lambda", "open")):
            raise DisallowedOperationError("disallowed token in equation string")
        try:
            import sympy  # noqa: PLC0415
        except ImportError as exc:
            raise ValueError(
                "polynomial_expr requires sympy which is not installed in this sandbox; "
                "use kind='quadratic' with coefficients [a,b,c] or kind='linear_system'"
            ) from exc

        sym = sympy.Symbol(var_name)
        lhs_s, sep, rhs_s = eq_str.partition("=")
        locals_map = {var_name: sym}
        lhs = sympy.parse_expr(lhs_s.replace("^", "**"), local_dict=locals_map, evaluate=True)
        expr = lhs - sympy.parse_expr(rhs_s.replace("^", "**"), local_dict=locals_map, evaluate=True) if sep else lhs
        sols = sympy.solve(expr, sym)
        return {"kind": kind, "variable": var_name, "solutions": [str(s) for s in sols[:16]]}
    raise DisallowedOperationError(f"unsupported solve_equation kind: {kind!r}")


def _validate_vector(vec: Any, max_len: int) -> list[float]:
    if not isinstance(vec, list) or not vec or len(vec) > max_len:
        raise ValueError(f"vector must be a non-empty list of at most {max_len} numbers")
    out: list[float] = []
    for x in vec:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
            raise ValueError("vector entries must be finite numbers")
        out.append(float(x))
    return out


def run_statistics(args: Mapping[str, Any], *, max_len: int = 10000) -> dict[str, Any]:
    op = str(args.get("op", ""))
    x = _validate_vector(args.get("x"), max_len)
    if op == "summary":
        return {
            "op": op,
            "n": len(x),
            "sum": sum(x),
            "mean": _stats.fmean(x),
            "median": _stats.median(x),
            "min": min(x),
            "max": max(x),
            "stdev_sample": _stats.stdev(x) if len(x) >= 2 else None,
            "stdev_pop": _stats.pstdev(x),
        }
    if op in ("correlation", "linear_regression"):
        y = _validate_vector(args.get("y"), max_len)
        if len(x) != len(y) or len(x) < 2:
            raise ValueError(f"{op} requires equal-length vectors x and y with length >= 2")
        mx, my = _stats.fmean(x), _stats.fmean(y)
        sxx = sum((xi - mx) ** 2 for xi in x)
        syy = sum((yi - my) ** 2 for yi in y)
        sxy = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y, strict=True))
        if sxx <= 0:
            raise ValueError("zero variance in x")
        slope = sxy / sxx
        intercept = my - slope * mx
        r = sxy / math.sqrt(sxx * syy) if syy > 0 else None
        if op == "correlation":
            return {"op": op, "n": len(x), "pearson_r": r}
        return {"op": op, "n": len(x), "slope": slope, "intercept": intercept, "pearson_r": r}
    raise DisallowedOperationError(f"unsupported statistics op: {op!r}")


def _require_bounded_int(value: Any, name: str, *, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        if isinstance(value, float) and value.is_integer() and not isinstance(value, bool):
            value = int(value)
        else:
            raise ValueError(f"{name} must be an integer")
    if value < lo or value > hi:
        raise ValueError(f"{name}={value} outside allowed range [{lo}, {hi}]")
    return int(value)


def _format_bounded_int(value: int, *, max_digits: int = 250) -> Any:
    s = str(value)
    digits = len(s) - (1 if s.startswith("-") else 0)
    if digits > max_digits:
        raise ValueError(f"integer result exceeds {max_digits}-digit bound ({digits} digits)")
    return value if abs(value) <= 10**15 else s


def _factorize_bounded(n: int) -> dict[int, int]:
    """Deterministic bounded prime factorization for 1 <= n <= 10^12."""
    rem = _require_bounded_int(n, "n", lo=1, hi=10**12)
    factors: dict[int, int] = {}
    while rem % 2 == 0:
        factors[2] = factors.get(2, 0) + 1
        rem //= 2
    while rem % 3 == 0:
        factors[3] = factors.get(3, 0) + 1
        rem //= 3
    d = 5
    while d * d <= rem:
        while rem % d == 0:
            factors[d] = factors.get(d, 0) + 1
            rem //= d
        d2 = d + 2
        while rem % d2 == 0:
            factors[d2] = factors.get(d2, 0) + 1
            rem //= d2
        d += 6
    if rem > 1:
        factors[rem] = factors.get(rem, 0) + 1
    return factors


def _extended_gcd(a: int, b: int) -> tuple[int, int, int]:
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    return old_r, old_s, old_t


def run_verify_substitution(args: Mapping[str, Any], *, max_exponent_abs: float = 1000.0) -> dict[str, Any]:
    subs = args.get("substitutions")
    if not isinstance(subs, Mapping) or not subs:
        raise ValueError("substitutions must be a non-empty JSON object of variable -> number")
    tol_raw = args.get("tolerance", 1e-6)
    if isinstance(tol_raw, bool) or not isinstance(tol_raw, (int, float)) or not math.isfinite(float(tol_raw)):
        raise ValueError("tolerance must be a finite number")
    tol = float(tol_raw)
    if not (1e-12 <= tol <= 1.0):
        raise ValueError("tolerance must lie in [1e-12, 1.0]")

    eq_list_raw = args.get("equations")
    eq_single = args.get("equation")
    if eq_list_raw is not None:
        if not isinstance(eq_list_raw, list) or not eq_list_raw or len(eq_list_raw) > 8:
            raise ValueError("equations must be a non-empty list of at most 8 relations")
        relations = [str(e) for e in eq_list_raw]
    elif isinstance(eq_single, str) and eq_single.strip():
        relations = [eq_single]
    else:
        raise ValueError("provide either 'equation' or non-empty 'equations'")

    checks: list[dict[str, Any]] = []
    rel_ops = ("<=", ">=", "==", "=", "<", ">")
    for rel in relations:
        rel_s = rel.strip()
        if not rel_s or len(rel_s) > 512:
            raise ValueError("each equation/inequality must be 1..512 characters")
        matched_op = None
        lhs_s = rhs_s = ""
        for op_tok in rel_ops:
            if op_tok in rel_s:
                parts = rel_s.split(op_tok)
                if len(parts) != 2:
                    raise ValueError(f"relation must have exactly one comparator {op_tok!r}: {rel_s!r}")
                matched_op = "=" if op_tok == "==" else op_tok
                lhs_s, rhs_s = parts[0].strip(), parts[1].strip()
                break
        if matched_op is None:
            raise ValueError(f"relation missing comparator (=, <=, >=, <, >): {rel_s!r}")
        lhs_val = _eval_safe_expr(lhs_s, variables=subs, max_exponent_abs=max_exponent_abs)
        rhs_val = _eval_safe_expr(rhs_s, variables=subs, max_exponent_abs=max_exponent_abs)
        diff = lhs_val - rhs_val
        abs_res = abs(diff)
        if matched_op == "=":
            sat = abs_res <= tol * max(1.0, abs(lhs_val), abs(rhs_val))
        elif matched_op == "<=":
            sat = diff <= tol * max(1.0, abs(lhs_val), abs(rhs_val))
        elif matched_op == ">=":
            sat = diff >= -tol * max(1.0, abs(lhs_val), abs(rhs_val))
        elif matched_op == "<":
            sat = diff < -tol * max(1.0, abs(lhs_val), abs(rhs_val))
        else:
            sat = diff > tol * max(1.0, abs(lhs_val), abs(rhs_val))
        checks.append({
            "relation": rel_s,
            "operator": matched_op,
            "lhs": lhs_val,
            "rhs": rhs_val,
            "residual": diff,
            "abs_residual": abs_res,
            "satisfied": bool(sat),
        })

    all_ok = all(c["satisfied"] for c in checks)
    max_abs_res = max(c["abs_residual"] for c in checks)
    out: dict[str, Any] = {
        "all_satisfied": all_ok,
        "tolerance": tol,
        "max_abs_residual": max_abs_res,
        "checks": checks,
    }
    if len(checks) == 1:
        out["satisfied"] = checks[0]["satisfied"]
        out["lhs"] = checks[0]["lhs"]
        out["rhs"] = checks[0]["rhs"]
        out["residual"] = checks[0]["residual"]
    return out


def run_number_theory(args: Mapping[str, Any]) -> dict[str, Any]:
    op = str(args.get("op", ""))
    if op == "prime_factorize":
        n = _require_bounded_int(args.get("n"), "n", lo=1, hi=10**12)
        fac = _factorize_bounded(n)
        num_div = 1
        sum_div = 1
        for p, e in fac.items():
            num_div *= e + 1
            sum_div *= (p ** (e + 1) - 1) // (p - 1)
        is_prime = n > 1 and len(fac) == 1 and next(iter(fac.values())) == 1
        return {
            "op": op,
            "n": n,
            "factors": {str(p): e for p, e in sorted(fac.items())},
            "is_prime": is_prime,
            "num_divisors": num_div,
            "sum_divisors": _format_bounded_int(sum_div),
        }
    if op == "totient":
        n = _require_bounded_int(args.get("n"), "n", lo=1, hi=10**12)
        fac = _factorize_bounded(n)
        phi = n
        for p in fac:
            phi = (phi // p) * (p - 1)
        return {"op": op, "n": n, "totient": phi}
    if op == "mod_pow":
        a = _require_bounded_int(args.get("a"), "a", lo=-(10**18), hi=10**18)
        exp = _require_bounded_int(args.get("exp"), "exp", lo=0, hi=10**18)
        mod = _require_bounded_int(args.get("mod"), "mod", lo=1, hi=10**18)
        return {"op": op, "result": _format_bounded_int(pow(a, exp, mod))}
    if op == "mod_inverse":
        a = _require_bounded_int(args.get("a"), "a", lo=-(10**18), hi=10**18)
        mod = _require_bounded_int(args.get("mod"), "mod", lo=2, hi=10**18)
        if math.gcd(a, mod) != 1:
            raise ValueError(f"modular inverse does not exist: gcd({a}, {mod}) != 1")
        return {"op": op, "result": _format_bounded_int(pow(a, -1, mod))}
    if op == "gcd_lcm":
        vals_raw = args.get("values")
        if not isinstance(vals_raw, list) or not (2 <= len(vals_raw) <= 64):
            raise ValueError("gcd_lcm requires 'values' list of 2..64 integers")
        vals = [_require_bounded_int(v, "values[i]", lo=-(10**15), hi=10**15) for v in vals_raw]
        g = abs(vals[0])
        l_val = abs(vals[0])
        for v in vals[1:]:
            av = abs(v)
            g = math.gcd(g, av)
            if l_val == 0 or av == 0:
                l_val = 0
            else:
                l_val = (l_val // math.gcd(l_val, av)) * av
                if l_val > 10**30:
                    raise ValueError("lcm exceeds 10^30 bound")
        return {"op": op, "gcd": g, "lcm": _format_bounded_int(l_val)}
    if op == "crt":
        rems_raw = args.get("remainders")
        mods_raw = args.get("moduli")
        if (
            not isinstance(rems_raw, list)
            or not isinstance(mods_raw, list)
            or len(rems_raw) != len(mods_raw)
            or not (2 <= len(rems_raw) <= 16)
        ):
            raise ValueError("crt requires equal-length remainders and moduli lists of length 2..16")
        rems = [_require_bounded_int(r, "remainders[i]", lo=-(10**15), hi=10**15) for r in rems_raw]
        mods = [_require_bounded_int(m, "moduli[i]", lo=1, hi=10**12) for m in mods_raw]
        x = rems[0] % mods[0]
        m = mods[0]
        for r_i, m_i in zip(rems[1:], mods[1:]):
            g, s, _ = _extended_gcd(m, m_i)
            diff = r_i - x
            if diff % g != 0:
                raise ValueError("inconsistent congruences in CRT system")
            lcm = (m // g) * m_i
            if lcm > 10**30:
                raise ValueError("combined CRT modulus exceeds 10^30 bound")
            step = ((diff // g) * s) % (m_i // g)
            x = (x + m * step) % lcm
            m = lcm
        return {"op": op, "solution": _format_bounded_int(x), "modulus": _format_bounded_int(m)}
    raise DisallowedOperationError(f"unsupported number_theory op: {op!r}")


def run_combinatorics(args: Mapping[str, Any]) -> dict[str, Any]:
    op = str(args.get("op", ""))
    if op == "nCr":
        n = _require_bounded_int(args.get("n"), "n", lo=0, hi=2000)
        r = _require_bounded_int(args.get("r"), "r", lo=0, hi=n)
        return {"op": op, "n": n, "r": r, "result": _format_bounded_int(math.comb(n, r))}
    if op == "nPr":
        n = _require_bounded_int(args.get("n"), "n", lo=0, hi=2000)
        r = _require_bounded_int(args.get("r"), "r", lo=0, hi=n)
        return {"op": op, "n": n, "r": r, "result": _format_bounded_int(math.perm(n, r))}
    if op == "factorial":
        n = _require_bounded_int(args.get("n"), "n", lo=0, hi=200)
        return {"op": op, "n": n, "result": _format_bounded_int(math.factorial(n))}
    if op == "multinomial":
        counts_raw = args.get("counts")
        if not isinstance(counts_raw, list) or not (1 <= len(counts_raw) <= 32):
            raise ValueError("multinomial requires 'counts' list of 1..32 non-negative integers")
        counts = [_require_bounded_int(c, "counts[i]", lo=0, hi=200) for c in counts_raw]
        total = sum(counts)
        if total > 200:
            raise ValueError("multinomial sum(counts) exceeds 200 bound")
        res = math.factorial(total)
        for c in counts:
            res //= math.factorial(c)
        return {"op": op, "total": total, "result": _format_bounded_int(res)}
    if op == "derangements":
        n = _require_bounded_int(args.get("n"), "n", lo=0, hi=100)
        if n == 0:
            d = 1
        elif n == 1:
            d = 0
        else:
            d_prev2, d_prev1 = 1, 0
            for i in range(2, n + 1):
                d_prev2, d_prev1 = d_prev1, (i - 1) * (d_prev1 + d_prev2)
            d = d_prev1
        return {"op": op, "n": n, "result": _format_bounded_int(d)}
    if op == "catalan":
        n = _require_bounded_int(args.get("n"), "n", lo=0, hi=200)
        c = math.comb(2 * n, n) // (n + 1)
        return {"op": op, "n": n, "result": _format_bounded_int(c)}
    if op == "binomial_prob":
        n = _require_bounded_int(args.get("n"), "n", lo=0, hi=1000)
        k = _require_bounded_int(args.get("k"), "k", lo=0, hi=n)
        p_raw = args.get("p")
        if isinstance(p_raw, bool) or not isinstance(p_raw, (int, float)) or not math.isfinite(float(p_raw)):
            raise ValueError("p must be a finite number in [0, 1]")
        p = float(p_raw)
        if not (0.0 <= p <= 1.0):
            raise ValueError("p must lie in [0, 1]")

        def _pmf(j: int) -> float:
            if p == 0.0:
                return 1.0 if j == 0 else 0.0
            if p == 1.0:
                return 1.0 if j == n else 0.0
            log_p = (
                math.lgamma(n + 1)
                - math.lgamma(j + 1)
                - math.lgamma(n - j + 1)
                + j * math.log(p)
                + (n - j) * math.log1p(-p)
            )
            return math.exp(log_p) if log_p > -745.0 else 0.0

        pmf_k = _pmf(k)
        cdf_le = min(1.0, sum(_pmf(j) for j in range(0, k + 1)))
        cdf_ge = min(1.0, sum(_pmf(j) for j in range(k, n + 1)))
        return {"op": op, "n": n, "k": k, "p": p, "pmf": pmf_k, "cdf_le": cdf_le, "cdf_ge": cdf_ge}
    raise DisallowedOperationError(f"unsupported combinatorics op: {op!r}")


def _validate_poly_coeffs(raw: Any, *, max_degree: int = 24) -> list[float]:
    if not isinstance(raw, list) or not (1 <= len(raw) <= max_degree + 1):
        raise ValueError(f"coefficients must be a list of 1..{max_degree + 1} finite numbers [c_d, ..., c_0]")
    coeffs: list[float] = []
    for c in raw:
        if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(float(c)):
            raise ValueError("polynomial coefficients must be finite numbers")
        coeffs.append(float(c))
    # Strip leading zeros while keeping at least [0.0]
    while len(coeffs) > 1 and abs(coeffs[0]) == 0.0:
        coeffs.pop(0)
    return coeffs


def _poly_eval(coeffs: Sequence[float], x: float) -> float:
    acc = 0.0
    for c in coeffs:
        acc = acc * x + c
    return acc


def _poly_deriv(coeffs: Sequence[float]) -> list[float]:
    d = len(coeffs) - 1
    if d <= 0:
        return [0.0]
    return [coeffs[i] * (d - i) for i in range(d)]


def _poly_real_roots_bounded(coeffs: list[float]) -> list[float]:
    """Deterministic real-root finder for degree <= 12 using exact low-degree formulas, Cauchy bound,
    adaptive sign-change bracketing + derivative critical points, bisection, and safeguarded Newton polish."""
    c = list(coeffs)
    while len(c) > 1 and abs(c[0]) < 1e-15:
        c.pop(0)
    deg = len(c) - 1
    if deg == 0:
        return []
    if deg == 1:
        return [-c[1] / c[0]]
    if deg == 2:
        a, b, k = c
        disc = b * b - 4.0 * a * k
        if disc < -1e-12:
            return []
        sq = math.sqrt(max(0.0, disc))
        r1 = (-b - sq) / (2.0 * a)
        r2 = (-b + sq) / (2.0 * a)
        return sorted([r1]) if abs(r1 - r2) < 1e-10 else sorted([r1, r2])

    roots: list[float] = []
    # Deflate exact x = 0 roots
    while len(c) > 1 and abs(c[-1]) < 1e-15:
        if 0.0 not in roots:
            roots.append(0.0)
        c.pop()
    deg = len(c) - 1
    if deg <= 2:
        roots.extend(_poly_real_roots_bounded(c))
        return _dedup_roots(roots)

    lead = c[0]
    monic = [v / lead for v in c]
    cauchy = min(1e6, 1.0 + max(abs(v) for v in monic[1:]))
    dp = _poly_deriv(monic)

    # Collect critical points recursively so even-multiplicity tangent roots are always probed
    probe_xs: list[float] = [-cauchy, cauchy]
    if deg <= 8:
        probe_xs.extend(_poly_real_roots_bounded(dp))
    # Dense grid across [-cauchy, cauchy] plus fine grid near [-20, 20]
    n_grid = 1200
    for i in range(n_grid + 1):
        probe_xs.append(-cauchy + (2.0 * cauchy) * i / n_grid)
    inner = min(cauchy, 20.0)
    for i in range(401):
        probe_xs.append(-inner + (2.0 * inner) * i / 400)
    probe_xs = sorted(set(probe_xs))

    def _polish(x0: float) -> float:
        x = x0
        for _ in range(30):
            fx = _poly_eval(monic, x)
            if abs(fx) < 1e-13:
                break
            dfx = _poly_eval(dp, x)
            if abs(dfx) < 1e-14:
                break
            nx = x - fx / dfx
            if not math.isfinite(nx) or abs(nx - x) > cauchy:
                break
            x = nx
        return x

    def _bisect(lo: float, hi: float, flo: float) -> float:
        a_lo, b_hi, fa = lo, hi, flo
        for _ in range(80):
            mid = 0.5 * (a_lo + b_hi)
            fm = _poly_eval(monic, mid)
            if abs(fm) < 1e-13 or abs(b_hi - a_lo) < 1e-13:
                return _polish(mid)
            if (fa <= 0.0 <= fm) or (fm <= 0.0 <= fa):
                b_hi = mid
            else:
                a_lo, fa = mid, fm
        return _polish(0.5 * (a_lo + b_hi))

    vals = [_poly_eval(monic, x) for x in probe_xs]
    for i, (x, fx) in enumerate(zip(probe_xs, vals)):
        if abs(fx) < 1e-7:
            cand = _polish(x)
            if abs(_poly_eval(monic, cand)) < 1e-6:
                roots.append(cand)
        if i + 1 < len(probe_xs):
            fx_next = vals[i + 1]
            if (fx < 0.0 < fx_next) or (fx_next < 0.0 < fx):
                cand = _bisect(x, probe_xs[i + 1], fx)
                if abs(_poly_eval(monic, cand)) < 1e-6:
                    roots.append(cand)

    return _dedup_roots(roots)


def _dedup_roots(roots: Sequence[float], tol: float = 1e-5) -> list[float]:
    out: list[float] = []
    for r in sorted(roots):
        if not out or abs(r - out[-1]) > tol:
            out.append(0.0 if abs(r) < 1e-12 else r)
    return out


def run_poly_calculus(args: Mapping[str, Any]) -> dict[str, Any]:
    op = str(args.get("op", ""))
    coeffs = _validate_poly_coeffs(args.get("coefficients"), max_degree=24)
    if op == "evaluate":
        x_raw = args.get("x")
        if isinstance(x_raw, bool) or not isinstance(x_raw, (int, float)) or not math.isfinite(float(x_raw)):
            raise ValueError("evaluate requires finite numeric 'x'")
        x = float(x_raw)
        val = _poly_eval(coeffs, x)
        if not math.isfinite(val):
            raise ValueError("non-finite polynomial evaluation")
        return {"op": op, "x": x, "value": val}
    if op == "derivative":
        order = _require_bounded_int(args.get("order", 1), "order", lo=1, hi=10)
        cur = list(coeffs)
        for _ in range(order):
            cur = _poly_deriv(cur)
        res: dict[str, Any] = {"op": op, "order": order, "coefficients": cur}
        if args.get("x") is not None:
            x_raw = args["x"]
            if isinstance(x_raw, bool) or not isinstance(x_raw, (int, float)) or not math.isfinite(float(x_raw)):
                raise ValueError("x must be a finite number")
            res["x"] = float(x_raw)
            res["value_at_x"] = _poly_eval(cur, float(x_raw))
        return res
    if op == "integral":
        d = len(coeffs) - 1
        anti = [coeffs[i] / (d - i + 1) for i in range(len(coeffs))] + [0.0]
        res = {"op": op, "antiderivative_coefficients": anti}
        if args.get("a") is not None or args.get("b") is not None:
            a_raw, b_raw = args.get("a"), args.get("b")
            for name, v in (("a", a_raw), ("b", b_raw)):
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                    raise ValueError(f"definite integral requires finite numeric '{name}'")
            a_f, b_f = float(a_raw), float(b_raw)
            val = _poly_eval(anti, b_f) - _poly_eval(anti, a_f)
            if not math.isfinite(val):
                raise ValueError("non-finite definite integral")
            res["a"] = a_f
            res["b"] = b_f
            res["definite_integral"] = val
        return res
    if op == "real_roots":
        if len(coeffs) - 1 > 12:
            raise ValueError("real_roots supports polynomial degree <= 12")
        roots = _poly_real_roots_bounded(coeffs)
        residuals = [abs(_poly_eval(coeffs, r)) for r in roots]
        return {
            "op": op,
            "degree": len(coeffs) - 1,
            "real_roots": [round(r, 10) for r in roots],
            "max_residual": max(residuals) if residuals else 0.0,
        }
    raise DisallowedOperationError(f"unsupported poly_calculus op: {op!r}")


# ---------------------------------------------------------------------------
# Request validation & executors (Local CPU + Baseten Linux Sandbox adapter)
# ---------------------------------------------------------------------------


def validate_tool_call(call: ToolCall, bounds: Mapping[str, Any] = DEFAULT_BOUNDS) -> Optional[ToolResult]:
    """Return an error ``ToolResult`` if the call violates tool allowlist, schema, or input bounds."""
    if call.tool not in TOOL_SCHEMAS:
        return ToolResult(False, "unknown_tool", call.tool, error_message=f"tool {call.tool!r} is not allowlisted")
    if not isinstance(call.arguments, dict):
        return ToolResult(False, "schema_error", call.tool, error_message="arguments must be a JSON object")
    serialized = json.dumps(call.arguments, ensure_ascii=False)
    if len(serialized) > int(bounds["max_input_chars"]):
        return ToolResult(
            False, "validation_error", call.tool,
            error_message=f"input size {len(serialized)} exceeds bound {bounds['max_input_chars']}",
        )
    schema = TOOL_SCHEMAS[call.tool]["parameters"]
    allowed_keys = set(schema["properties"].keys())
    unknown = set(call.arguments.keys()) - allowed_keys
    if unknown:
        return ToolResult(False, "schema_error", call.tool, error_message=f"unexpected arguments: {sorted(unknown)}")
    missing = [k for k in schema["required"] if k not in call.arguments]
    if missing:
        return ToolResult(False, "schema_error", call.tool, error_message=f"missing required arguments: {missing}")
    return None


def _dispatch_operation(tool: str, arguments: Mapping[str, Any], bounds: Mapping[str, Any]) -> Any:
    if tool == "arithmetic":
        val = eval_safe_arithmetic(
            arguments["expression"], max_exponent_abs=float(bounds["max_exponent_abs"])
        )
        return {"result": val}
    if tool == "unit_conversion":
        return convert_units(arguments["value"], arguments["from_unit"], arguments["to_unit"])
    if tool == "solve_equation":
        return run_solve_equation(arguments, max_dim=int(bounds["max_matrix_dim"]))
    if tool == "matrix_ops":
        return run_matrix_op(arguments, max_dim=int(bounds["max_matrix_dim"]))
    if tool == "statistics":
        return run_statistics(arguments, max_len=int(bounds["max_vector_len"]))
    if tool == "verify_substitution":
        return run_verify_substitution(arguments, max_exponent_abs=float(bounds["max_exponent_abs"]))
    if tool == "number_theory":
        return run_number_theory(arguments)
    if tool == "combinatorics":
        return run_combinatorics(arguments)
    if tool == "poly_calculus":
        return run_poly_calculus(arguments)
    raise DisallowedOperationError(f"unknown tool: {tool}")


class ToolExecutor(Protocol):
    backend_name: str
    network_isolated: bool

    def execute(self, call: ToolCall) -> ToolResult: ...
    def close(self) -> None: ...


class LocalBoundedToolExecutor:
    """Deterministic local CPU executor enforcing schema validation, AST allowlist, timeout, and output cap."""

    backend_name = "local_cpu_bounded"
    network_isolated = True

    def __init__(self, bounds: Optional[Mapping[str, Any]] = None) -> None:
        self.bounds = {**DEFAULT_BOUNDS, **(dict(bounds) if bounds else {})}
        self._pool = ThreadPoolExecutor(max_workers=2)

    def execute(self, call: ToolCall) -> ToolResult:
        started = time.monotonic()
        bad = validate_tool_call(call, self.bounds)
        if bad is not None:
            return bad
        timeout = float(self.bounds["per_call_timeout_seconds"])
        future = self._pool.submit(_dispatch_operation, call.tool, call.arguments, self.bounds)
        try:
            out = future.result(timeout=timeout)
        except FutureTimeout:
            return ToolResult(
                False, "timeout", call.tool,
                error_message=f"call exceeded {timeout:.1f}s timeout",
                elapsed_seconds=round(time.monotonic() - started, 4),
            )
        except DisallowedOperationError as exc:
            return ToolResult(
                False, "disallowed_operation", call.tool,
                error_message=str(exc),
                elapsed_seconds=round(time.monotonic() - started, 4),
            )
        except (ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
            return ToolResult(
                False, "validation_error", call.tool,
                error_message=str(exc),
                elapsed_seconds=round(time.monotonic() - started, 4),
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult(
                False, "runtime_error", call.tool,
                error_message=f"{type(exc).__name__}: {exc}"[:300],
                elapsed_seconds=round(time.monotonic() - started, 4),
            )

        out_text = json.dumps(out, ensure_ascii=False, sort_keys=True)
        max_out = int(self.bounds["max_output_chars"])
        truncated = len(out_text) > max_out
        if truncated:
            out_text = out_text[:max_out]
        return ToolResult(
            ok=True,
            error_class="ok",
            tool=call.tool,
            output=out,
            output_text=out_text,
            elapsed_seconds=round(time.monotonic() - started, 4),
            truncated=truncated,
        )

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


# _HOST_ONLY_BEGIN_
# Fixed trusted JSON-dispatch program sent to Baseten Sandbox (never model-authored code).
# Built directly from this module's pure-stdlib allowlisted dispatch functions (above the
# host-only marker) + a 15-line fixed stdin/stdout JSON wrapper so ALL FIVE allowlisted tools
# (arithmetic, unit_conversion, solve_equation, matrix_ops, statistics) behave identically
# inside Baseten Linux microVMs without ever touching __file__ or host code.
_BASETEN_DISPATCH_TAIL = (
    "\n\nif __name__ == '__main__':\n"
    "    import sys as _sys\n"
    "    _req = json.loads(_sys.stdin.read())\n"
    "    _bounds = {**DEFAULT_BOUNDS, **(_req.get('bounds') or {})}\n"
    "    try:\n"
    "        _out = _dispatch_operation(_req['tool'], _req['arguments'], _bounds)\n"
    "        print(json.dumps({'ok': True, 'output': _out}, ensure_ascii=False))\n"
    "    except DisallowedOperationError as _exc:\n"
    "        print(json.dumps({'ok': False, 'error_class': 'disallowed_operation', 'error': str(_exc)}))\n"
    "    except (ValueError, TypeError, ZeroDivisionError, OverflowError) as _exc:\n"
    "        print(json.dumps({'ok': False, 'error_class': 'validation_error', 'error': str(_exc)}))\n"
    "    except Exception as _exc:\n"
    "        print(json.dumps({'ok': False, 'error_class': 'runtime_error', 'error': f'{type(_exc).__name__}: {_exc}'[:300]}))\n"
)


def build_baseten_fixed_runner() -> str:
    """Return the fixed trusted pure-Python JSON-dispatch script for Baseten Sandbox execution."""
    src = Path(__file__).read_text(encoding="utf-8")
    core, sep, _rest = src.partition("# _HOST_ONLY_BEGIN_")
    if not sep:
        raise RuntimeError("missing _HOST_ONLY_BEGIN_ marker in verified_solver.py")
    return core + _BASETEN_DISPATCH_TAIL


_BASETEN_FIXED_RUNNER = build_baseten_fixed_runner()


class BasetenBoundedToolExecutor:
    """Adapter wrapping ``halo.environments.sandbox.baseten.BasetenSandbox`` for Linux jobs.

    SECURITY DISCLOSURE: Per ``logs/wave_g/baseten_preflight.json``, Baseten Sandboxes are
    NOT network-isolated (HTTP proxy egress succeeds). Therefore this executor NEVER runs
    arbitrary model-generated Python; it only invokes a fixed trusted JSON-dispatch runner
    after strict host-side schema validation. No secret env vars or host mounts are injected.
    """

    backend_name = "baseten_sandbox_bounded"
    network_isolated = False

    def __init__(
        self,
        *,
        sandbox_factory: Optional[Callable[[], Any]] = None,
        bounds: Optional[Mapping[str, Any]] = None,
        cpu: int = 1,
        memory_gib: float = 1.0,
        idle_ttl: str = "2m",
        max_cost_usd: Optional[float] = None,
    ) -> None:
        self.bounds = {**DEFAULT_BOUNDS, **(dict(bounds) if bounds else {})}
        self.cpu = cpu
        self.memory_gib = memory_gib
        self.idle_ttl = idle_ttl
        self.max_cost_usd = float(max_cost_usd) if max_cost_usd is not None else None
        self._sandbox_factory = sandbox_factory
        self._sandbox: Any = None
        self._session: Any = None
        self.sessions_created = 0
        self._session_opened_monotonic: Optional[float] = None
        self.sandbox_wall_seconds = 0.0
        self.calls_executed = 0
        self.budget_exceeded_count = 0

    def _ensure_session(self) -> Any:
        if self._session is None:
            if self._sandbox_factory is not None:
                self._sandbox = self._sandbox_factory()
            else:
                from halo.environments.sandbox.baseten import BasetenSandbox  # noqa: PLC0415

                self._sandbox = BasetenSandbox(
                    cpu=self.cpu, idle_ttl=self.idle_ttl, max_concurrency=1, create_timeout=120.0
                )
            self._session = self._sandbox.open_session() if hasattr(self._sandbox, "open_session") else self._sandbox
            self.sessions_created += 1
            self._session_opened_monotonic = time.monotonic()
        return self._session

    def current_sandbox_wall_seconds(self) -> float:
        live = (time.monotonic() - self._session_opened_monotonic) if self._session_opened_monotonic is not None else 0.0
        return round(self.sandbox_wall_seconds + live, 4)

    def estimated_cost_usd(self) -> float:
        rate_per_hour = self.cpu * BASETEN_SANDBOX_USD_PER_VCPU_HOUR + self.memory_gib * BASETEN_SANDBOX_USD_PER_GIB_HOUR
        return round((self.current_sandbox_wall_seconds() / 3600.0) * rate_per_hour, 5)

    def execute(self, call: ToolCall) -> ToolResult:
        started = time.monotonic()
        bad = validate_tool_call(call, self.bounds)
        if bad is not None:
            return bad
        if self.max_cost_usd is not None and self.estimated_cost_usd() >= self.max_cost_usd:
            self.budget_exceeded_count += 1
            self.close()
            return ToolResult(
                False, "budget_exceeded", call.tool,
                error_message=f"Baseten sandbox spend cap (${self.max_cost_usd:.2f}) reached",
                elapsed_seconds=round(time.monotonic() - started, 4),
            )
        try:
            session = self._ensure_session()
            payload = json.dumps(
                {"tool": call.tool, "arguments": call.arguments, "bounds": self.bounds},
                ensure_ascii=False,
            )
            timeout = float(self.bounds["per_call_timeout_seconds"])
            raw = session.run(_BASETEN_FIXED_RUNNER, stdin=payload, timeout=timeout)
            self.calls_executed += 1
            elapsed = round(time.monotonic() - started, 4)
            stdout = str(getattr(raw, "stdout", "") or "").strip()
            stderr = str(getattr(raw, "stderr", "") or "").strip()
            raw_err = getattr(raw, "error", None)
            timed_out = bool(getattr(raw, "timed_out", False))
            if timed_out:
                return ToolResult(
                    False, "timeout", call.tool,
                    error_message=f"sandbox call exceeded {timeout:.1f}s timeout",
                    elapsed_seconds=elapsed,
                    sandbox_cpu_seconds=round(elapsed * self.cpu, 4),
                )
            if not stdout:
                msg = str(raw_err or stderr or "empty stdout from sandbox")[:300]
                return ToolResult(
                    False, "sandbox_infra_error", call.tool,
                    error_message=msg,
                    elapsed_seconds=elapsed,
                    sandbox_cpu_seconds=round(elapsed * self.cpu, 4),
                )
            # Parse last non-empty JSON line from stdout
            last_line = [ln for ln in stdout.splitlines() if ln.strip()][-1]
            parsed = json.loads(last_line)
            max_out = int(self.bounds["max_output_chars"])
            if not parsed.get("ok"):
                err_cls = str(parsed.get("error_class") or "validation_error")
                if err_cls not in ERROR_CLASSES:
                    err_cls = "runtime_error"
                return ToolResult(
                    False, err_cls, call.tool,
                    error_message=str(parsed.get("error", "sandbox op error"))[:300],
                    elapsed_seconds=elapsed,
                    sandbox_cpu_seconds=round(elapsed * self.cpu, 4),
                )
            out_text = json.dumps(parsed["output"], ensure_ascii=False, sort_keys=True)
            truncated = len(out_text) > max_out
            return ToolResult(
                ok=True,
                error_class="ok",
                tool=call.tool,
                output=parsed["output"],
                output_text=out_text[:max_out],
                elapsed_seconds=elapsed,
                sandbox_cpu_seconds=round(elapsed * self.cpu, 4),
                truncated=truncated,
            )
        except Exception as exc:  # noqa: BLE001
            elapsed = round(time.monotonic() - started, 4)
            return ToolResult(
                False, "sandbox_infra_error", call.tool,
                error_message=f"{type(exc).__name__}: {exc}"[:300],
                elapsed_seconds=elapsed,
                sandbox_cpu_seconds=round(elapsed * self.cpu, 4),
            )

    def close(self) -> None:
        if self._session_opened_monotonic is not None:
            self.sandbox_wall_seconds += time.monotonic() - self._session_opened_monotonic
            self._session_opened_monotonic = None
        if self._session is not None and self._session is not self._sandbox:
            try:
                self._session.close()
            finally:
                self._session = None
        else:
            self._session = None
        if self._sandbox is not None:
            try:
                self._sandbox.close()
            finally:
                self._sandbox = None


# ---------------------------------------------------------------------------
# Gemma-4 native tool-call parsing & multi-turn solver loop
# ---------------------------------------------------------------------------

_GEMMA4_CALL_RE = re.compile(r"<\|tool_call>call:([a-zA-Z0-9_]+)(\{.*?\})<tool_call\|>", re.DOTALL)
_GEMMA4_QUOTE_RE = re.compile(r'<\|"\|>(.*?)<\|"\|>', re.DOTALL)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def parse_bounded_tool_call(text: str) -> tuple[Optional[ToolCall], Optional[str]]:
    """Parse native Gemma-4 tool-call tag ``<|tool_call>call:<name>{...}<tool_call|>``.

    Supports standard JSON inside braces as well as Gemma-4 ``<|"|>`` quoted strings.
    Returns ``(ToolCall, None)`` on valid parse, ``(None, None)`` if no call tag appears,
    or ``(None, error_reason)`` on malformed native call syntax.
    """
    if "<|tool_call>" not in text:
        return None, None
    match = _GEMMA4_CALL_RE.search(text)
    if match is None:
        return None, "malformed_native_tool_call_tag"
    tool_name = match.group(1)
    raw_args = match.group(2)
    # Convert Gemma-4 <|\"|> string delimiters to JSON strings, protecting string bodies while quoting bare keys
    placeholders: list[str] = []

    def _stash_gemma_str(m: re.Match[str]) -> str:
        idx = len(placeholders)
        placeholders.append(json.dumps(m.group(1)))
        return f"@@GEMMA4_STR_{idx}@@"

    def _stash_json_str(m: re.Match[str]) -> str:
        idx = len(placeholders)
        placeholders.append(m.group(0))
        return f"@@GEMMA4_STR_{idx}@@"

    normalized = _GEMMA4_QUOTE_RE.sub(_stash_gemma_str, raw_args)
    normalized = re.sub(r'"(?:\\.|[^"\\])*"', _stash_json_str, normalized)
    # Quote bare unquoted keys if Gemma-4 style {expression:"..."} is emitted
    normalized = re.sub(r'([{,]\s*)([a-zA-Z_][a-zA-Z0-9_]*)(\s*:)', r'\1"\2"\3', normalized)
    for idx, literal in enumerate(placeholders):
        normalized = normalized.replace(f"@@GEMMA4_STR_{idx}@@", literal)
    try:
        args = json.loads(normalized)
    except json.JSONDecodeError as exc:
        return None, f"invalid_call_arguments_json: {exc.msg}"
    if not isinstance(args, dict):
        return None, "call_arguments_not_object"
    return ToolCall(tool=tool_name, arguments=args, raw_call=match.group(0)), None


def format_tool_response(result: ToolResult) -> str:
    payload = (
        {"ok": True, "output": result.output}
        if result.ok
        else {"ok": False, "error_class": result.error_class, "error": result.error_message}
    )
    return f"<|tool_response>response:{result.tool}{json.dumps(payload, ensure_ascii=False, sort_keys=True)}<tool_response|>"


class ModelTurnOutput(dataclasses.dataclass if False else object):
    pass


@dataclasses.dataclass(frozen=True)
class GenerationStep:
    text: str
    generated_tokens: int
    gpu_seconds: float = 0.0


class ModelBackend(Protocol):
    def generate(self, prompt: str, *, max_tokens: int, seed: int) -> GenerationStep: ...


class MockModelBackend:
    """Deterministic scripted model backend for CPU unit tests (zero network/GPU)."""

    def __init__(self, turns_by_task_substr: Mapping[str, Sequence[GenerationStep]]) -> None:
        self._scripts = {k: list(v) for k, v in turns_by_task_substr.items()}
        self._cursors: dict[str, int] = {}

    def generate(self, prompt: str, *, max_tokens: int, seed: int) -> GenerationStep:
        for key, steps in self._scripts.items():
            if key in prompt:
                idx = self._cursors.get(key, 0)
                self._cursors[key] = idx + 1
                if idx < len(steps):
                    return steps[idx]
                return steps[-1]
        return GenerationStep(text="No scripted response. \\boxed{0}", generated_tokens=10, gpu_seconds=0.05)


def _extract_numeric_tokens(obj: Any) -> list[float]:
    nums: list[float] = []
    if isinstance(obj, bool):
        return nums
    if isinstance(obj, (int, float)) and math.isfinite(float(obj)):
        nums.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            nums.extend(_extract_numeric_tokens(v))
    elif isinstance(obj, list):
        for v in obj:
            nums.extend(_extract_numeric_tokens(v))
    elif isinstance(obj, str):
        for m in re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", obj):
            try:
                nums.append(float(m))
            except ValueError:
                pass
    return nums


def result_used_in_text(result: ToolResult, subsequent_text: str, rel_tol: float = 0.02) -> bool:
    """True when at least one numeric value returned by a successful tool call appears in later text."""
    if not result.ok or result.output is None:
        return False
    returned_nums = _extract_numeric_tokens(result.output)
    later_nums = _extract_numeric_tokens(subsequent_text)
    if not returned_nums or not later_nums:
        return False
    for r in returned_nums:
        for t in later_nums:
            if abs(r - t) <= rel_tol * max(abs(r), 1e-9):
                return True
    return False


def solve_task_with_tools(
    *,
    task_id: str,
    question: str,
    model: ModelBackend,
    executor: ToolExecutor,
    seed: int = 0,
    bounds: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Run one task through the bounded multi-turn solver loop.

    IMPORTANT: ``question`` contains ONLY the user problem — never any gold answer or hidden grader.
    """
    cfg = {**DEFAULT_BOUNDS, **(dict(bounds) if bounds else {})}
    max_calls = int(cfg["max_tool_calls_per_task"])
    max_tokens = int(cfg["max_total_generated_tokens"])

    started = time.monotonic()
    transcript = f"Question: {question}\n"
    generated_tokens = 0
    gpu_seconds = 0.0
    sandbox_cpu_seconds = 0.0
    call_records: list[dict[str, Any]] = []
    assistant_chunks: list[str] = []
    completed = False

    while generated_tokens < max_tokens:
        remaining = max_tokens - generated_tokens
        step = model.generate(transcript, max_tokens=remaining, seed=seed)
        generated_tokens += int(step.generated_tokens)
        gpu_seconds += float(step.gpu_seconds)
        transcript += step.text
        assistant_chunks.append(step.text)

        parsed_call, parse_err = parse_bounded_tool_call(step.text)
        if parse_err is not None:
            res = ToolResult(False, "schema_error", "unknown", error_message=parse_err)
            call_records.append({"result": dataclasses.asdict(res), "after_chunk_idx": len(assistant_chunks)})
            transcript += "\n" + format_tool_response(res) + "\n"
            if len(call_records) >= max_calls:
                break
            continue

        if parsed_call is None:
            completed = True
            break

        if len(call_records) >= max_calls:
            res = ToolResult(
                False, "budget_exceeded", parsed_call.tool,
                error_message=f"exceeded max_tool_calls_per_task={max_calls}",
            )
            call_records.append({"call": dataclasses.asdict(parsed_call), "result": dataclasses.asdict(res),
                                 "after_chunk_idx": len(assistant_chunks)})
            transcript += "\n" + format_tool_response(res) + "\n"
            break

        res = executor.execute(parsed_call)
        sandbox_cpu_seconds += res.sandbox_cpu_seconds
        call_records.append({
            "call": dataclasses.asdict(parsed_call),
            "result": dataclasses.asdict(res),
            "after_chunk_idx": len(assistant_chunks),
        })
        transcript += "\n" + format_tool_response(res) + "\n"

    # Annotate whether each successful tool output was referenced in later assistant turns
    for rec in call_records:
        later_text = "\n".join(assistant_chunks[rec["after_chunk_idx"]:])
        res_obj = ToolResult(**rec["result"])
        rec["output_used"] = result_used_in_text(res_obj, later_text)

    final_assistant_text = "\n".join(assistant_chunks)
    boxed_matches = _BOXED_RE.findall(final_assistant_text)
    extracted = boxed_matches[-1].strip() if boxed_matches else None

    return {
        "task_id": task_id,
        "seed": seed,
        "completed": completed and extracted is not None,
        "extracted_answer": extracted,
        "final_assistant_text": final_assistant_text,
        "generated_tokens": generated_tokens,
        "gpu_seconds": round(gpu_seconds, 4),
        "sandbox_cpu_seconds": round(sandbox_cpu_seconds, 4),
        "wall_seconds": round(time.monotonic() - started, 4),
        "tool_calls": call_records,
        "executor_backend": executor.backend_name,
        "executor_network_isolated": executor.network_isolated,
    }


# ---------------------------------------------------------------------------
# Hidden grading (strictly outside tool loop) & matched evaluation metrics
# ---------------------------------------------------------------------------


def default_hidden_grader(extracted: Optional[str], gold: str, rel_tol: float = 0.01) -> bool:
    """Deterministic hidden check run strictly outside the tool interface."""
    if extracted is None:
        return False
    e_s, g_s = extracted.strip(), str(gold).strip()
    if e_s == g_s:
        return True
    try:
        ef, gf = float(e_s), float(g_s)
        return abs(ef - gf) <= rel_tol * max(abs(gf), 1e-12)
    except ValueError:
        return False


def compute_solver_metrics(
    runs: Sequence[Mapping[str, Any]],
    hidden_golds: Mapping[str, str],
    *,
    no_tool_correct_by_task: Optional[Mapping[str, bool]] = None,
    gpu_usd_per_hour: float = HF_RTX_PRO_6000_USD_PER_HOUR,
    sandbox_usd_per_vcpu_hour: float = BASETEN_SANDBOX_USD_PER_VCPU_HOUR,
    sandbox_usd_per_gib_hour: float = BASETEN_SANDBOX_USD_PER_GIB_HOUR,
    sandbox_memory_gib: float = 1.0,
    grader: Callable[[Optional[str], str], bool] = default_hidden_grader,
) -> dict[str, Any]:
    """Compute complete Verified Solver evaluation metrics against hidden golds and optional no-tool baseline."""
    n = len(runs)
    if n == 0:
        raise ValueError("runs must be non-empty")

    correct_count = 0
    completed_count = 0
    total_calls = 0
    valid_calls = 0
    successful_calls = 0
    used_output_calls = 0
    unnecessary_calls_no_tool = 0
    unnecessary_calls_unused = 0
    error_breakdown: dict[str, int] = {}

    total_tokens = 0
    total_gpu_s = 0.0
    total_sandbox_cpu_s = 0.0
    latencies: list[float] = []

    for run in runs:
        tid = str(run["task_id"])
        if tid not in hidden_golds:
            raise ValueError(f"missing hidden gold for task {tid!r}")
        is_correct = bool(grader(run.get("extracted_answer"), hidden_golds[tid]))
        if is_correct:
            correct_count += 1
        if run.get("completed"):
            completed_count += 1
        total_tokens += int(run.get("generated_tokens", 0))
        total_gpu_s += float(run.get("gpu_seconds", 0.0))
        total_sandbox_cpu_s += float(run.get("sandbox_cpu_seconds", 0.0))
        latencies.append(float(run.get("wall_seconds", 0.0)))

        no_tool_ok = bool(no_tool_correct_by_task.get(tid, False)) if no_tool_correct_by_task else False
        for call in run.get("tool_calls", []):
            total_calls += 1
            res = call["result"]
            ecls = str(res["error_class"])
            error_breakdown[ecls] = error_breakdown.get(ecls, 0) + 1
            if ecls not in ("unknown_tool", "schema_error", "disallowed_operation", "budget_exceeded"):
                valid_calls += 1
            if res.get("ok"):
                successful_calls += 1
                if call.get("output_used"):
                    used_output_calls += 1
                else:
                    unnecessary_calls_unused += 1
            if no_tool_ok:
                unnecessary_calls_no_tool += 1

    lat_sorted = sorted(latencies)
    p90_idx = min(len(lat_sorted) - 1, int(math.ceil(0.90 * len(lat_sorted))) - 1)
    gpu_cost_usd = total_gpu_s * gpu_usd_per_hour / 3600.0
    sandbox_cost_usd = (
        total_sandbox_cpu_s * (sandbox_usd_per_vcpu_hour + sandbox_memory_gib * sandbox_usd_per_gib_hour) / 3600.0
    )
    total_cost_usd = gpu_cost_usd + sandbox_cost_usd

    return {
        "n_tasks": n,
        "verified_correct": correct_count,
        "verified_correctness": round(correct_count / n, 5),
        "task_completion_rate": round(completed_count / n, 5),
        "total_tool_calls": total_calls,
        "valid_tool_call_rate": round(valid_calls / total_calls, 5) if total_calls else None,
        "invalid_tool_call_rate": round((total_calls - valid_calls) / total_calls, 5) if total_calls else None,
        "successful_execution_rate": round(successful_calls / total_calls, 5) if total_calls else None,
        "use_of_returned_results_rate": round(used_output_calls / successful_calls, 5) if successful_calls else None,
        "unnecessary_call_rate_vs_no_tool": (
            round(unnecessary_calls_no_tool / total_calls, 5) if (total_calls and no_tool_correct_by_task is not None) else None
        ),
        "unused_successful_call_rate": round(unnecessary_calls_unused / successful_calls, 5) if successful_calls else None,
        "error_class_breakdown": error_breakdown,
        "mean_generated_tokens": round(total_tokens / n, 2),
        "gpu_seconds_total": round(total_gpu_s, 3),
        "gpu_seconds_per_correct": round(total_gpu_s / correct_count, 3) if correct_count else None,
        "sandbox_cpu_seconds_total": round(total_sandbox_cpu_s, 3),
        "gpu_cost_usd": round(gpu_cost_usd, 6),
        "sandbox_cost_usd": round(sandbox_cost_usd, 6),
        "total_cost_usd": round(total_cost_usd, 6),
        "total_system_cost_per_correct_usd": round(total_cost_usd / correct_count, 6) if correct_count else None,
        "median_latency_seconds": round(_stats.median(lat_sorted), 4),
        "p90_latency_seconds": round(lat_sorted[p90_idx], 4),
    }
