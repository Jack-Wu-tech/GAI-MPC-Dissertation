"""Validation and common numerical representation for the LP judge and QP."""
from __future__ import annotations

import math
from decimal import Decimal
from numbers import Real

import numpy as np
from scipy.optimize import linprog

SET_TOL = 1e-6
LP_TOL = 1e-9


class CandidateError(ValueError):
    pass


class EmptySet(ValueError):
    pass


class NumericalUndecided(ValueError):
    pass


def validate_system(C, lower, upper, N=None):
    arrays = tuple(np.asarray(value) if type(value) is np.ndarray else np.asarray(value, dtype=object)
                   for value in (C, lower, upper))
    C, lower, upper = arrays
    if C.ndim != 2 or (N is not None and C.shape[1] != N):
        raise CandidateError("C must have shape (m, N)")
    if lower.shape != (C.shape[0],) or upper.shape != lower.shape:
        raise CandidateError("lower and upper must each have shape (m,)")
    validated = []
    for arr in arrays:
        if arr.dtype.kind == "O":
            if any(not isinstance(x, Real) or isinstance(x, (bool, np.bool_)) for x in arr.flat):
                raise CandidateError("constraint entries must be real numbers")
            arr = arr.astype(float)
        elif arr.dtype.kind not in "iuf":
            raise CandidateError("constraint entries must be real numbers")
        validated.append(arr.copy(order="C"))
    C, lower, upper = validated
    if not np.all(np.isfinite(C)):
        raise CandidateError("C contains non-finite coefficients")
    if np.any(np.isnan(lower)) or np.any(np.isnan(upper)):
        raise CandidateError("bounds contain NaN")
    if np.any(np.isposinf(lower)) or np.any(np.isneginf(upper)):
        raise CandidateError("infinity points into the feasible interval")
    if np.any(lower > upper):
        raise CandidateError("lower exceeds upper")
    return C, lower, upper


def call_candidate(fn, N, dt, rate, F, u_prev):
    try:
        C, lower, upper = fn(N, dt, rate, F, u_prev)
    except Exception as exc:
        raise CandidateError(f"candidate call: {type(exc).__name__}: {exc}") from exc
    try:
        return validate_system(C, lower, upper, N)
    except (ValueError, TypeError, OverflowError) as exc:
        raise CandidateError(f"candidate format: {exc}") from exc


def normalized_rows(system):
    """Return equivalent two-sided rows and their original indices.

    Keep the scale and norm separate because their product can exceed float64.
    Use each endpoint's exponent to avoid intermediate overflow in its ratio.
    """
    C, lower, upper = system
    rows, lb, ub, mapping = [], [], [], []
    for index, (row, lo, hi) in enumerate(zip(C, lower, upper)):
        if np.isneginf(lo) and np.isposinf(hi):
            continue
        scale = np.max(np.abs(row.astype(np.longdouble)), initial=0)
        if scale == 0:
            if lo <= 0 <= hi:
                continue
            raise EmptySet(f"zero row {index} excludes zero")
        scaled = row / scale
        norm = math.sqrt(float(np.dot(scaled, scaled)))
        unit = np.asarray(scaled / norm, dtype=float)
        if np.any((row != 0) & (unit == 0)):
            raise NumericalUndecided(f"row {index} loses a coefficient after normalization")
        divisor, shift = np.frexp(scale)

        def endpoint(value):
            if not np.isfinite(value) or value == 0:
                return float(value)
            mantissa, exponent = np.frexp(np.longdouble(value))
            try:
                converted = math.ldexp(float(mantissa / divisor) / norm, int(exponent) - int(shift))
            except OverflowError as exc:
                raise NumericalUndecided(f"nonrepresentable normalized bound in row {index}") from exc
            if converted == 0:
                raise NumericalUndecided(f"normalized bound underflows in row {index}")
            return converted

        rows.append(unit)
        lb.append(endpoint(lo))
        ub.append(endpoint(hi))
        mapping.append({"original_row": index, "max_abs_coefficient": float(scale),
                        "norm_of_scaled_row": norm})
    return np.array(rows, dtype=float).reshape(len(rows), C.shape[1]), np.array(lb), np.array(ub), mapping


def residuals(system, u):
    C, lower, upper = system[:3]
    with np.errstate(over="ignore", invalid="ignore"):
        values = C @ u
        return np.where(np.isfinite(lower), lower - values, -np.inf), np.where(
            np.isfinite(upper), values - upper, -np.inf)


def point_in_set(system, u):
    try:
        lo, hi = residuals(normalized_rows(system), np.asarray(u))
    except EmptySet:
        return False
    return bool(np.maximum(np.max(lo, initial=0), np.max(hi, initial=0)) <= LP_TOL)


def _sides(normalized):
    C, lo, up, mapping = normalized
    return [(sign * row, sign * bound, meta["original_row"], side)
            for row, l, h, meta in zip(C, lo, up, mapping)
            for sign, bound, side in ((1, h, "upper"), (-1, l, "lower"))
            if np.isfinite(bound)]


def _lp(objective, rows):
    A = np.vstack([r[0] for r in rows]) if rows else None
    b = np.array([r[1] for r in rows]) if rows else None
    return linprog(objective, A_ub=A, b_ub=b, bounds=[(None, None)] * len(objective),
                   method="highs", options={"primal_feasibility_tolerance": LP_TOL,
                                            "dual_feasibility_tolerance": LP_TOL})


def _lp_max(rows, a, threshold):
    res = _lp(-a, rows)
    if res.status == 0:
        return {"status": "optimal", "point": res.x}
    if res.status == 3:
        witness = _lp(np.zeros_like(a), rows + [(-a, -threshold, None, None)])
        return {"status": "unbounded", "point": witness.x if witness.status == 0 else None}
    return {"status": "undecided", "message": str(res.message), "code": int(res.status)}


def _raw_residuals(system, u):
    lo, up = residuals(system, u)
    values = []
    for sign, bounds, signed in ((-1, system[1], lo), (1, system[2], up)):
        side = []
        for row, bound, value in zip(system[0], bounds, signed):
            if not np.isfinite(bound):
                side.append(None)
            elif np.isfinite(value):
                side.append(float(value))
            else:
                dot = sum(Decimal(str(x)) * Decimal(str(y)) for x, y in zip(row, u))
                side.append(str(sign * (dot - Decimal(str(bound)))))
        values.append(side)
    return {"lower": values[0], "upper": values[1]}


def compare_sets(ref, cand, tolerance=SET_TOL):
    R, S = (validate_system(*system) for system in (ref, cand))
    result = {"pass": False, "undecided": False, "too_loose": [], "too_tight": [],
              "tolerance_N": tolerance, "feasibility": {}, "directions": {}}
    try:
        sides = []
        for name, system in (("reference", R), ("candidate", S)):
            try:
                rows = _sides(normalized_rows(system))
            except EmptySet as exc:
                if name == "reference":
                    raise RuntimeError("reference constraint set is empty") from exc
                return {**result, "candidate_status": "empty", "reason": str(exc)}
            # HiGHS can discard tiny matrix entries and treat huge finite bounds
            # as infinity. Preserve the rows for QP and decline an LP verdict.
            if any(abs(b) >= 1e20 or np.any((np.abs(a) < 1e-9) & (a != 0))
                   for a, b, _, _ in rows):
                raise NumericalUndecided(f"{name} rows exceed the reliable HiGHS coefficient range")
            fit = _lp(np.zeros(system[0].shape[1]), rows)
            result["feasibility"][name] = {"code": int(fit.status), "message": str(fit.message)}
            if fit.status == 2:
                if name == "reference":
                    raise RuntimeError("reference constraint set is empty")
                return {**result, "candidate_status": "empty", "reason": "candidate LP is infeasible"}
            if fit.status != 0 or not _satisfies(rows, fit.x):
                raise NumericalUndecided(f"{name} feasibility could not be verified")
            result["feasibility"][name]["witness"] = fit.x.tolist()
            sides.append(rows)
        for label, base, tests in (("too_loose", sides[1], sides[0]), ("too_tight", sides[0], sides[1])):
            checks = []
            for a, bound, index, side in tests:
                probe = _lp_max(base, a, bound + 2 * tolerance)
                point = probe.get("point")
                info = {"original_row_index": index, "side": side, "status": probe["status"]}
                checks.append(info)
                if point is None or not _satisfies(base, point):
                    result["undecided"] = True
                    info.update(status="undecided", message=probe.get("message", "no verified LP point"))
                    continue
                excess = float(a @ point - bound)
                info["excess_N"] = excess
                if excess > tolerance:
                    result[label].append({**info, "direction": "candidate_" + label,
                                          "excess": excess, "witness": point.tolist(),
                                          "normalized_row": a.tolist(), "normalized_rhs": bound,
                                          "reference_residuals": _raw_residuals(R, point),
                                          "candidate_residuals": _raw_residuals(S, point)})
                elif probe["status"] == "unbounded":
                    result["undecided"] = True
                    info["status"] = "undecided"
            result["directions"][label] = checks
    except NumericalUndecided as exc:
        return {**result, "undecided": True, "reason": str(exc)}
    result["pass"] = not (result["undecided"] or result["too_loose"] or result["too_tight"])
    return result


def _satisfies(rows, point):
    return point is not None and np.all(np.isfinite(point)) and all(
        a @ point - b <= LP_TOL * 4 for a, b, _, _ in rows)
