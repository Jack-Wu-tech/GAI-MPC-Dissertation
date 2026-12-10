"""Numerical core excerpted from the registered transfer worker dependence (see inventory.json)."""
import numpy as np
from scipy.optimize import LinearConstraint, minimize
from transfer_study_constraints import (SET_TOL, CandidateError, EmptySet, NumericalUndecided,
                                        call_candidate, normalized_rows, residuals)


TIME = {"A": {"dt": 0.05, "rate": 4.0, "force_limit": 4.0, "horizon": 30},
        "B": {"dt": 0.10, "rate": 8.0, "force_limit": 4.0, "horizon": 15}}


def compile_candidate(source: str):
    ns = {"np": np}
    exec(compile(source, "<candidate>", "exec"), ns)
    return ns["build_constraints"]


def make_model(dt):
    horizon = round(1.5 / dt)
    transition = np.array([[1.0, dt], [0.0, 1.0]])
    gain = np.array([0.5 * dt ** 2, dt])
    free = np.vstack([np.linalg.matrix_power(transition, k) for k in range(1, horizon + 1)])
    forced = np.zeros((2 * horizon, horizon))
    for k in range(horizon):
        for j in range(k + 1):
            forced[2 * k:2 * k + 2, j] = np.linalg.matrix_power(transition, k - j) @ gain
    weights = np.tile(dt * np.array([8.0, 1.0]), horizon)
    weights[-2:] += [16.0, 3.0]
    hessian = forced.T @ (weights[:, None] * forced) + 0.12 * dt * np.eye(horizon)
    linear_map = forced.T @ (weights[:, None] * free)
    return transition, gain, hessian, linear_map


def solve_plan(model, state, previous, N, qp):
    _, _, hessian, linear_map = model
    linear = linear_map @ state
    C, lower, upper, _ = qp
    equality = lower == upper
    constraints = [LinearConstraint(C[mask], lower[mask], upper[mask])
                   for mask in (equality, ~equality) if np.any(mask)]
    return minimize(lambda u: 0.5 * u @ hessian @ u + linear @ u,
                    np.full(N, previous), jac=lambda u: hessian @ u + linear,
                    method="SLSQP", constraints=constraints,
                    options={"ftol": 1e-10, "maxiter": 300})


def closed_loop_candidate(fn, task, profile, *, first_step_only=False):
    cfg = TIME[task]
    N, dt, F, rate = (cfg[k] for k in ("horizon", "dt", "force_limit", "rate"))
    model = make_model(dt)
    transition, gain, _, _ = model
    state = np.array([profile["x"], profile["v"]], dtype=float)
    previous = float(profile["previous_force"])
    steps = 1 if first_step_only else round(DURATION / dt)
    records, attempts = [], []
    failure = None
    for k in range(steps):
        attempt = {"step": k, "args": {"N": N, "dt": dt, "rate": rate, "force_limit": F,
                                       "u_prev": previous}, "raw": None, "qp": None, "U": None,
                   "lower_residual": None, "upper_residual": None,
                   "raw_lower_residual": None, "raw_upper_residual": None}
        attempts.append(attempt)
        try:
            attempt["raw"] = call_candidate(fn, N, dt, rate, F, previous)
            attempt["qp"] = normalized_rows(attempt["raw"])
        except (CandidateError, EmptySet) as exc:
            failure = {"stage": "candidate", "category": "candidate_failure", "message": str(exc)}
            break
        except NumericalUndecided as exc:
            failure = {"stage": "normalization", "category": "numerical_undecided", "message": str(exc)}
            break
        sol = solve_plan(model, state, previous, N, attempt["qp"])
        plan = np.asarray(sol.x, dtype=float).copy()
        attempt["U"] = plan
        attempt["solver"] = {"status": int(sol.status), "message": str(sol.message),
                             "success": bool(sol.success), "iterations": int(sol.nit)}
        attempt["lower_residual"], attempt["upper_residual"] = residuals(attempt["qp"], plan)
        attempt["raw_lower_residual"], attempt["raw_upper_residual"] = residuals(attempt["raw"], plan)
        if not sol.success:
            failure = {"stage": "qp", "category": "qp_nonconvergence", "message": str(sol.message)}
            break
        worst = np.maximum(np.max(attempt["lower_residual"], initial=0), np.max(attempt["upper_residual"], initial=0))
        if not np.all(np.isfinite(plan)) or not np.isfinite(worst) or worst > SET_TOL:
            failure = {"stage": "qp_residual", "category": "numerical_undecided",
                       "message": "solver plan failed candidate constraint back-substitution"}
            break
        action = float(plan[0])
        before = state
        state = transition @ state + gain * action
        records.append({"step": k, "time_s": (k + 1) * dt, "state_before": before.tolist(),
                        "request_force": action, "applied_force": action, "next_state": state.tolist(),
                        "status": int(sol.status), "iterations": int(sol.nit),
                        "magnitude_excess": max(0.0, abs(action) - F),
                        "slew_excess": max(0.0, abs(action - previous) - rate * dt)})
        previous = action
    if failure is not None:
        failure["step"] = len(records)
    tail = [r["next_state"] for r in records if r["time_s"] >= 5.5 - 1e-9]
    tail_x, tail_v = np.max(np.abs(tail), axis=0).tolist() if tail else (None, None)
    mag = [r["magnitude_excess"] for r in records]
    slew = [r["slew_excess"] for r in records]
    mag_count, slew_count = (sum(v > SET_TOL for v in values) for values in (mag, slew))
    complete = len(records) == steps
    joint = complete and not mag_count and not slew_count and tail_x is not None and tail_x <= .05 and tail_v <= .05
    unassessed = [] if complete else ["remaining_steps", "full_run_violation_counts", "final_state",
                                     "full_tracking_integral", "full_tail_window"]
    return {"status": "completed" if complete else "partial" if records else "failed",
            "steps_expected": steps, "steps_completed": len(records), "candidate_calls": len(attempts),
            "failure": failure, "unassessed": unassessed,
            "magnitude_violation_steps": mag_count if records else None,
            "slew_violation_steps": slew_count if records else None,
            "max_magnitude_excess": max(mag, default=None), "max_slew_excess": max(slew, default=None),
            "tail_samples": len(tail), "tail_max_abs_x": tail_x, "tail_max_abs_v": tail_v,
            "integral_abs_position_m_s": sum(abs(r["next_state"][0]) * dt for r in records) if records else None,
            "end_position_m": float(state[0]) if records else None,
            "end_velocity_m_s": float(state[1]) if records else None,
            "joint_pass": bool(joint), "records": records, "attempts": attempts,
            "task": task, "profile": profile.get("name"), "dt": dt, "N": N}


DURATION = 6.0
