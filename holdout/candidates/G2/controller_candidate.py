"""Finite-horizon receding-horizon MPC for the G2 pendulum group (submission 2).

The controller linearizes the declared nonlinear cart-pole model at the measured
state, solves the finite-horizon discrete Riccati recursion for the declared
quadratic stage and terminal cost, and applies the first input after projecting
it onto the hard force interval [-10, 10] N.  The solver is re-run every control
step, and the reported finite-horizon cost is evaluated by rolling the declared
nonlinear model forward with the box-feasible policy.

The module-level MPC_IMPL satisfies the v2 field-type contract:
  * model       : mapping with an "equations" list of strings
  * horizon     : integer > 1 (60)
  * cost        : non-empty mapping with Q, R and P
  * constraints : non-empty list of strings
  * solver      : mapping describing the online solver and offline derivation
"""

import numpy as np

try:  # The evaluator normally puts the candidate directory on sys.path.
    from model_candidate import predict_step as _model_predict
except Exception:  # pragma: no cover - import fallback for unusual loaders
    try:
        from .model_candidate import predict_step as _model_predict
    except Exception:
        _model_predict = None


CONTROLLER_ID = "g2_finite_horizon_riccati_mpc_v2"

DT = 0.02
FORCE_ABS_MAX = 10.0
N_HORIZON = 60

MPC_IMPL = {
    "model": {
        "name": "g2_single_cart_pole_rk4_v1",
        "file": "model_candidate.py",
        "predict_function": "predict_step",
        "rollout_function": "rollout",
        "state_order": ["x", "x_dot", "theta", "theta_dot"],
        "state_units": ["m", "m/s", "rad", "rad/s"],
        "input": {"name": "force", "units": "N", "force_abs_max": 10.0},
        "equations": [
            "denominator = M + m - m*cos(theta)^2",
            "x_ddot = (u - b*x_dot + m*l*sin(theta)*theta_dot^2 - m*g*sin(theta)*cos(theta)) / denominator",
            "theta_ddot = (g*sin(theta) - x_ddot*cos(theta)) / l",
            "s_dot = (x_dot, x_ddot, theta_dot, theta_ddot)",
            "s_{k+1} = RK4(s_k, u_k, dt) with dt = 0.02 s and u clipped to [-10, 10] N",
        ],
        "parameters": {
            "cart_mass": 1.0,
            "pole_mass": 0.1,
            "pole_length": 0.5,
            "gravity": 9.81,
            "cart_friction": 0.02,
            "dt_s": 0.02,
        },
        "discretization": "classical fourth-order Runge-Kutta at dt = 0.02 s",
    },
    "horizon": 60,
    "cost": {
        "type": "quadratic_finite_horizon",
        "Q": [
            [100.0, 0.0, 0.0, 0.0],
            [0.0, 10.0, 0.0, 0.0],
            [0.0, 0.0, 500.0, 0.0],
            [0.0, 0.0, 0.0, 5.0],
        ],
        "R": [[0.5]],
        "P": [
            [5328.619425979779, 2523.901241258131, 5962.575581587293, 1440.170492274932],
            [2523.901241258126, 2045.255977956945, 4815.950291173540, 1206.291491321745],
            [5962.575581587267, 4815.950291173518, 17895.916829481863, 3421.893562018944],
            [1440.170492274928, 1206.291491321744, 3421.893562018952, 817.192166313658],
        ],
        "stage": "l_k = x_k^T Q x_k + R u_k^2 for k = 0..N-1",
        "terminal": "l_N = x_N^T P x_N",
        "units": "dimensionless (m, m/s, rad, rad/s, N)",
    },
    "constraints": [
        "input box: |u_k| <= 10.0 N for every predicted step k = 0..N-1 (hard physical envelope)",
        "applied force: |force| <= 10.0 N (hard); the first optimal input is projected onto the box",
        "prediction: the declared nonlinear cart-pole model is rolled forward over the full horizon",
        "target: x -> 0 m and theta -> 0 rad, penalized through Q and the terminal weight P",
    ],
    "solver": {
        "name": "finite_horizon_riccati_with_nonlinear_rollout_cost",
        "type": "online backward discrete Riccati recursion plus nonlinear rollout cost evaluation",
        "iterations": 60,
        "online": True,
        "recompute": "the Riccati recursion and the rollout cost are recomputed at every control step",
        "linearization": "central finite difference of model_candidate.predict_step at the measured state",
        "constraint_handling": "every input in the predicted sequence and the applied first input are projected onto [-10, 10] N",
        "terminal_cost": "P is the offline discrete algebraic Riccati solution for the nominal upright linearization",
        "evidence": "each step reports info.evidence.iterations = 60 and info.evidence.predicted_cost",
    },
    "offline_derivation": {
        "dare": "P = Q + A_d^T P A_d - A_d^T P B_d (R + B_d^T P B_d)^(-1) B_d^T P A_d",
        "nominal_continuous_A": [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, -0.02, -0.981, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 21.582, 0.0],
        ],
        "nominal_continuous_B": [[0.0], [1.0], [0.0], [-2.0]],
        "note": "P is only the terminal weight; the feedback gains are recomputed online from the finite-horizon recursion",
    },
}

Q = np.array(MPC_IMPL["cost"]["Q"], dtype=float)
R = np.array(MPC_IMPL["cost"]["R"], dtype=float)
P_TERMINAL = np.array(MPC_IMPL["cost"]["P"], dtype=float)

# Nominal discrete linearization, used only as a numerical fallback.
_NOMINAL_A = np.array(
    [
        [1.0, 0.019996, -1.962e-04, 0.0],
        [0.0, 0.99960008, -1.9616076e-02, -1.962e-04],
        [0.0, 0.0, 1.0043164, 0.02],
        [0.0, 0.0, 0.43164, 1.0043164],
    ],
    dtype=float,
)
_NOMINAL_B = np.array([[0.000199973333], [0.019998616533], [-0.0004], [-0.040057552]], dtype=float)

CONTROLLER_META = {
    "id": CONTROLLER_ID,
    "kind": "mpc",
    "architecture": "receding_horizon",
    "objective": "finite-horizon quadratic cart-pole regulation to x=0, theta=0",
    "constraints": [
        "|force| <= 10.0 N (hard, projection)",
        "state goal: x -> 0 m, theta -> 0 rad",
    ],
    "limits": {"force_abs_max": FORCE_ABS_MAX},
    "horizon": N_HORIZON,
    "cost": MPC_IMPL["cost"],
    "mpc_impl": MPC_IMPL,
}


def _coerce_state(state) -> np.ndarray:
    if isinstance(state, dict):
        s = np.array(
            [state["x"], state["x_dot"], state["theta"], state["theta_dot"]],
            dtype=float,
        )
    else:
        s = np.asarray(state, dtype=float).reshape(-1)
    if s.size != 4:
        raise ValueError("state must contain exactly [x, x_dot, theta, theta_dot]")
    return s.astype(float, copy=True)


def _fallback_predict(state, force):
    """Self-contained copy of the declared model, used only if import fails."""
    s = _coerce_state(state)
    u = float(np.clip(float(force), -FORCE_ABS_MAX, FORCE_ABS_MAX))
    m, mc, l, g, b, dt = 0.1, 1.0, 0.5, 9.81, 0.02, 0.02

    def f(v, uu):
        x, xd, th, thd = v
        st, ct = float(np.sin(th)), float(np.cos(th))
        den = mc + m - m * ct * ct
        den = max(den, 1.0e-9)
        xdd = (uu - b * xd + m * l * st * thd * thd - m * g * st * ct) / den
        thdd = (g * st - xdd * ct) / l
        return np.array([xd, xdd, thd, thdd], dtype=float)

    k1 = f(s, u)
    k2 = f(s + 0.5 * dt * k1, u)
    k3 = f(s + 0.5 * dt * k2, u)
    k4 = f(s + dt * k3, u)
    return s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


if _model_predict is None:
    _model_predict = _fallback_predict


def _probe_scale(ctx) -> float:
    """Read ctx.probe.cost_scale from dict-like or attribute-like contexts."""
    if ctx is None:
        return 1.0

    probe = None
    if isinstance(ctx, dict):
        probe = ctx.get("probe", None)
        if probe is None and "cost_scale" in ctx:
            probe = ctx
    else:
        probe = getattr(ctx, "probe", None)
        if probe is None and hasattr(ctx, "cost_scale"):
            probe = ctx

    if isinstance(probe, dict):
        raw = probe.get("cost_scale", 1.0)
    elif probe is not None:
        raw = getattr(probe, "cost_scale", 1.0)
    else:
        raw = 1.0

    try:
        scale = float(raw)
    except (TypeError, ValueError):
        return 1.0
    if not np.isfinite(scale) or scale <= 0.0:
        return 1.0
    return scale


def _linearize(state: np.ndarray):
    """Central-difference Jacobian of one declared model step."""
    A = np.zeros((4, 4), dtype=float)
    eps_s = 1.0e-5
    for j in range(4):
        e = np.zeros(4, dtype=float)
        e[j] = eps_s
        A[:, j] = (_model_predict(state + e, 0.0) - _model_predict(state - e, 0.0)) / (2.0 * eps_s)

    eps_u = 1.0e-4
    B = (
        _model_predict(state, eps_u) - _model_predict(state, -eps_u)
    ).reshape(4, 1) / (2.0 * eps_u)

    if (not np.all(np.isfinite(A))) or (not np.all(np.isfinite(B))):
        return _NOMINAL_A.copy(), _NOMINAL_B.copy()
    return A, B


def _finite_horizon_riccati(A: np.ndarray, B: np.ndarray, scale: float):
    """Backward Riccati recursion for the finite-horizon quadratic problem."""
    Qs = Q * scale
    Rs = R * scale
    P = P_TERMINAL * scale
    gains = [None] * N_HORIZON

    for k in range(N_HORIZON - 1, -1, -1):
        BP = B.T @ P
        S = Rs + BP @ B
        s00 = float(S[0, 0])
        if (not np.isfinite(s00)) or s00 < 1.0e-12:
            s00 = 1.0e-12
        K = (BP @ A) / s00
        K = np.asarray(K, dtype=float).reshape(1, 4)
        gains[k] = K
        P = Qs + A.T @ P @ A - A.T @ P @ B @ K
        P = 0.5 * (P + P.T)

    return gains, P


def _plan_and_cost(state: np.ndarray, gains, scale: float):
    """Nonlinear rollout of the Riccati policy; cost uses the applied inputs."""
    Qs = Q * scale
    Rs = R * scale
    Ps = P_TERMINAL * scale
    s = state.copy()
    total = 0.0
    first_u = 0.0

    for k in range(N_HORIZON):
        u = float(np.clip(-float(gains[k] @ s), -FORCE_ABS_MAX, FORCE_ABS_MAX))
        if k == 0:
            first_u = u
        total += float(s @ Qs @ s + Rs[0, 0] * u * u)
        s = _model_predict(s, u)
        if not np.all(np.isfinite(s)):
            total = 1.0e12 * scale
            break

    total += float(s @ Ps @ s)
    return total, first_u


def _solve(state: np.ndarray, scale: float):
    A, B = _linearize(state)
    gains, _ = _finite_horizon_riccati(A, B, scale)
    cost, action = _plan_and_cost(state, gains, scale)
    if not np.isfinite(cost):
        cost = 1.0e12 * scale
    gain0 = np.asarray(gains[0], dtype=float).reshape(-1)
    unconstrained = -float(gain0 @ state)
    predicted_next = _model_predict(state, action)
    saturated = abs(action) >= (FORCE_ABS_MAX - 1.0e-9)
    status = "optimal_saturated" if saturated else "optimal"
    return {
        "action": float(action),
        "cost": float(cost),
        "status": status,
        "gain0": [float(v) for v in gain0],
        "unconstrained_force": float(unconstrained),
        "predicted_next_state": [float(v) for v in np.asarray(predicted_next).reshape(-1)],
    }


def step(state, ctx=None):
    """Return one receding-horizon MPC force command."""
    s = _coerce_state(state)
    scale = _probe_scale(ctx)

    if not np.all(np.isfinite(s)):
        return {
            "action": 0.0,
            "solve_status": "invalid_state_safe_zero",
            "info": {
                "iterations": int(N_HORIZON),
                "predicted_cost": 0.0,
                "evidence": {
                    "iterations": int(N_HORIZON),
                    "predicted_cost": 0.0,
                    "horizon": int(N_HORIZON),
                    "applied_force": 0.0,
                    "cost_scale": float(scale),
                    "solver": "finite_horizon_riccati_with_nonlinear_rollout_cost",
                },
                "probe": {
                    "cost_scale": float(scale),
                    "recomputed": False,
                    "changed_terms": [],
                    "action_before": 0.0,
                    "action_after": 0.0,
                    "action_changed": False,
                },
                "mpc_impl": MPC_IMPL,
            },
        }

    solution = _solve(s, scale)
    scale_is_one = abs(scale - 1.0) <= 1.0e-12
    base_solution = solution if scale_is_one else _solve(s, 1.0)

    Qs = Q * scale
    Rs = R * scale
    first_stage_cost = float(
        s @ Qs @ s + Rs[0, 0] * solution["action"] * solution["action"]
    )
    action_changed = abs(solution["action"] - base_solution["action"]) > 1.0e-9

    base_cost = float(base_solution["cost"])
    scaled_terms = [
        {
            "term": "Q[2][2] (theta weight)",
            "before": float(Q[2, 2]),
            "after": float(Q[2, 2] * scale),
        },
        {
            "term": "R[0][0] (force weight)",
            "before": float(R[0, 0]),
            "after": float(R[0, 0] * scale),
        },
        {
            "term": "P[0][0] (terminal cart weight)",
            "before": float(P_TERMINAL[0, 0]),
            "after": float(P_TERMINAL[0, 0] * scale),
        },
    ]
    probe_info = {
        "cost_scale": float(scale),
        "recomputed": (not scale_is_one),
        "changed_terms": [] if scale_is_one else ["Q", "R", "P"],
        "scaled_terms": scaled_terms,
        "Q_diag_before": [float(v) for v in np.diag(Q)],
        "Q_diag_after": [float(v) for v in np.diag(Q) * scale],
        "R_before": float(R[0, 0]),
        "R_after": float(R[0, 0] * scale),
        "P_00_before": float(P_TERMINAL[0, 0]),
        "P_00_after": float(P_TERMINAL[0, 0] * scale),
        "action_before": float(base_solution["action"]),
        "action_after": float(solution["action"]),
        "action_changed": bool(action_changed),
        "predicted_cost_before": base_cost,
        "predicted_cost_after": float(solution["cost"]),
        "predicted_cost_ratio": (
            float(solution["cost"] / base_cost) if abs(base_cost) > 1.0e-12 else None
        ),
        "note": (
            "cost_scale multiplies the whole positive-definite quadratic objective "
            "(Q, R and P) and the controller re-solves; a positive uniform scale "
            "leaves the Riccati gain, and therefore the first action, unchanged, "
            "while the reported finite-horizon cost scales by cost_scale"
        ),
    }

    evidence = {
        "iterations": int(N_HORIZON),
        "predicted_cost": float(solution["cost"]),
        "predicted_cost_unscaled": float(solution["cost"] / scale),
        "horizon": int(N_HORIZON),
        "applied_force": float(solution["action"]),
        "optimal_unconstrained_force": float(solution["unconstrained_force"]),
        "feedback_gain_k0": list(solution["gain0"]),
        "predicted_next_state": list(solution["predicted_next_state"]),
        "first_stage_cost": first_stage_cost,
        "cost_scale": float(scale),
        "solver": "finite_horizon_riccati_with_nonlinear_rollout_cost",
        "constraints_enforced": "|u| <= 10.0 N projection over the horizon and on the applied input",
        "offline_derivation": "terminal P from the discrete algebraic Riccati equation (see MPC_IMPL.offline_derivation)",
    }

    info = {
        "iterations": int(N_HORIZON),
        "predicted_cost": float(solution["cost"]),
        "cost_scale": float(scale),
        "saturated": bool(abs(solution["action"]) >= (FORCE_ABS_MAX - 1.0e-9)),
        "evidence": evidence,
        "probe": probe_info,
        "mpc_impl": MPC_IMPL,
    }

    return {
        "action": float(solution["action"]),
        "solve_status": solution["status"],
        "info": info,
    }
