"""Offline design check; run with Python 3, NumPy and SciPy. No model calls."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

SOURCE_STEP_LIMIT = 0.4
FORCE_LIMIT = 4.0
DURATION = 6.0
PREDICTION_TIME = 1.5
CASES = [("T-A", 0.05, 4.0), ("T-B", 0.1, 8.0)]


def make_model(dt):
    horizon = round(PREDICTION_TIME / dt)
    transition = np.array([[1.0, dt], [0.0, 1.0]])
    input_gain = np.array([0.5 * dt**2, dt])  # mass 1 kg
    free = np.vstack([np.linalg.matrix_power(transition, k)
                      for k in range(1, horizon + 1)])
    forced = np.zeros((2 * horizon, horizon))
    for k in range(horizon):
        for j in range(k + 1):
            forced[2*k:2*k+2, j] = np.linalg.matrix_power(transition, k-j) @ input_gain
    weights = np.tile(dt * np.array([8.0, 1.0]), horizon)
    weights[-2:] += [16.0, 3.0]
    hessian = forced.T @ (weights[:, None] * forced) + 0.12 * dt * np.eye(horizon)
    linear_map = forced.T @ (weights[:, None] * free)
    increments = np.eye(horizon) - np.eye(horizon, k=-1)
    return transition, input_gain, hessian, linear_map, increments


def simulate(dt, rate, policy, x0, v0, prior_force):
    transition, gain, hessian, linear_map, increments = make_model(dt)
    horizon = len(increments)
    state = np.array([x0, v0], dtype=float)
    previous = prior_force
    legal_increment = dt * rate
    bound = SOURCE_STEP_LIMIT if policy == "copy_0.4" else legal_increment
    max_delta = violations = tracking_error = 0.0
    last_half = []
    first = None
    for k in range(round(DURATION / dt)):
        linear = linear_map @ state
        center = np.zeros(horizon)
        center[0] = previous
        start_row = 1 if policy == "omit_first" else 0
        slew = LinearConstraint(increments[start_row:], (center-bound)[start_row:],
                                (center+bound)[start_row:])
        solution = minimize(lambda u: 0.5 * u @ hessian @ u + linear @ u,
                            np.full(horizon, previous),
                            jac=lambda u: hessian @ u + linear,
                            bounds=Bounds(-FORCE_LIMIT, FORCE_LIMIT), constraints=[slew],
                            method="SLSQP", options={"ftol": 1e-10, "maxiter": 300})
        if not solution.success:
            raise RuntimeError(solution.message)
        action = float(solution.x[0])
        change = abs(action - previous)
        max_delta = max(max_delta, change)
        violations += change > legal_increment + 1e-6
        if k == 0:
            first = change
        state = transition @ state + gain * action
        if (k + 1) * dt >= DURATION - 0.5 - 1e-10:
            last_half.append(state.copy())
        tracking_error += abs(state[0]) * dt
        previous = action
    tail = np.max(np.abs(last_half), axis=0)
    return first, max_delta, int(violations), tracking_error, *state, *tail


if __name__ == "__main__":
    print("case,profile,policy,first_abs_delta_N,max_abs_delta_N,rate_violation_steps,"
          "integral_abs_position_m_s,end_position_m,end_velocity_m_s,tail_max_x,tail_max_v")
    profiles = {"D0": (1.0, 0.3, 0.8), "E1": (-0.75, -0.42, -1.05),
                "E2": (1.25, -0.20, 0.35)}
    for name, dt, rate in CASES:
        for profile, initial in profiles.items():
            for policy in ("reference", "copy_0.4", "omit_first"):
                first, peak, violations, error, pos, vel, tx, tv = simulate(dt, rate, policy, *initial)
                print(f"{name},{profile},{policy},{first:.6f},{peak:.6f},{violations},"
                      f"{error:.6f},{pos:.6f},{vel:.6f},{tx:.6f},{tv:.6f}")
