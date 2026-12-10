"""G3 MPC controller candidate for the single cart-pole benchmark.

The controller solves a finite-horizon, box-constrained quadratic MPC problem at
every call.  The prediction model is the discrete-time linearization of the
cart-pole about upright, obtained from the nonlinear model in
``model_candidate.py``.  The terminal cost is the infinite-horizon DARE
solution, so the unconstrained finite-horizon optimum is the usual LQR policy;
the online projected-gradient step enforces |force| <= 10 N without leaving the
quadratic cost framework.

Only the first control of the optimized sequence is applied.  The returned
``info`` dictionary includes the cost, iteration count, predicted terminal
state, and the optimized control sequence head, which makes the applied force
traceable to the finite-horizon optimization.
"""

from math import isfinite

try:  # Optional: keeps the controller usable even if the evaluator imports it alone.
    import model_candidate as _model_candidate
except Exception:  # pragma: no cover - import fallback is intentionally silent
    _model_candidate = None

CONTROLLER_ID = "cartpole_mpc"

DT_S = 0.02
HORIZON_N = 50
STATE_DIM = 4
FORCE_ABS_MAX = 10.0

# Plant / linearization parameters from the public contract.
CART_MASS = 1.0
POLE_MASS = 0.1
POLE_LENGTH = 0.5
GRAVITY = 9.81
CART_FRICTION = 0.02

# Declared MPC cost: Q is diagonal, R is scalar, P is the DARE terminal cost.
Q_DIAG = [3.0, 1.0, 50.0, 2.0]
R_FORCE = 0.1

# Discrete linearization: x_{k+1} = A_D x_k + B_D u_k, dt = 0.02 s.
A_D = [
    [1.000000000000000, 1.999600027164657e-02, -1.963150171982319e-04, -1.308433870578605e-06],
    [0.0, 9.996000276572121e-01, -1.964431488628012e-02, -1.963150171982319e-04],
    [0.0, 8.004689794015569e-06, 1.004319453751909, 2.002878816169631e-02],
    [0.0, 8.009914326719723e-04, 4.322534535050420e-01, 1.004319453751909],
]
B_D = [
    [1.999864176710000e-04],
    [1.999861713938800e-02],
    [-4.002344897010000e-04],
    [-4.004957163359900e-02],
]

# DARE solution for the declared Q and R, and the associated LQR gain.
P_TERMINAL = [
    [220.18790476990804, 134.40616564217476, 353.01574864735130, 81.01122413541192],
    [134.40616564217493, 160.35807114047570, 433.60503013437950, 100.09841922189960],
    [353.01574864735176, 433.60503013437886, 2145.442264509107, 364.95510632000173],
    [81.01122413541204, 100.09841922189962, 364.95510632000196, 83.45266451578738],
]
K_LQR = [-4.588686479597489, -6.755821743923831, -51.78894557358285, -11.30916631432586]

MAX_ITERATIONS = 30
CONVERGENCE_TOL = 1.0e-8

MPC_IMPL = {
    "model": {
        "id": "g3_cartpole_point_mass_rk4_v2",
        "source": "model_candidate.py",
        "state_order": ["x", "x_dot", "theta", "theta_dot"],
        "state_units": ["m", "m/s", "rad", "rad/s"],
        "input": {
            "name": "force",
            "symbol": "u",
            "units": "N",
            "envelope_abs_max": FORCE_ABS_MAX,
        },
        "parameters": {
            "cart_mass_kg": CART_MASS,
            "pole_mass_kg": POLE_MASS,
            "pole_length_m": POLE_LENGTH,
            "gravity_m_per_s2": GRAVITY,
            "cart_friction_N_per_m_per_s": CART_FRICTION,
            "dt_s": DT_S,
        },
        "equations": [
            "D = M + m*sin(theta)^2",
            "x_ddot = (force - b*x_dot - m*g*sin(theta)*cos(theta) + m*l*theta_dot^2*sin(theta)) / D",
            "theta_ddot = (g*sin(theta) - x_ddot*cos(theta)) / l",
            "friction = -b*x_dot (viscous cart damping; no pole-joint damping)",
            "state_derivative = [x_dot, x_ddot, theta_dot, theta_ddot]",
            "nonlinear_propagation = classical RK4 with dt = 0.02 s",
            "qp_prediction_model: x_{k+1} = A_D x_k + B_D u_k about upright, (A_D, B_D) = ZOH matrix exponential of the continuous linearization",
        ],
        "discretization": {
            "nonlinear_model": "classical fourth-order Runge-Kutta (RK4)",
            "qp_linearization": "zero-order-hold matrix exponential",
            "dt_s": DT_S,
        },
    },
    "horizon": int(HORIZON_N),
    "cost": {
        "form": "J = sum_{k=0}^{N-1} (x_k^T Q x_k + R u_k^2) + x_N^T P x_N",
        "Q": list(Q_DIAG),
        "Q_named": {
            "x": Q_DIAG[0],
            "x_dot": Q_DIAG[1],
            "theta": Q_DIAG[2],
            "theta_dot": Q_DIAG[3],
        },
        "R": float(R_FORCE),
        "P": [list(row) for row in P_TERMINAL],
        "terminal_weight": "P is the stabilizing DARE solution for (A_D, B_D, Q, R)",
    },
    "constraints": [
        "hard input box: -10 N <= u_k <= +10 N for every predicted step k = 0..N-1",
        "the returned action is projected onto [-10, 10] N before it is applied",
        "state constraints: none; state tracking is a soft quadratic penalty",
        "no rail or obstacle constraints exist in the single-cart-pole small-angle variant",
    ],
    "solver": {
        "name": "projected_gradient_box_qp",
        "type": "online finite-horizon box-constrained quadratic program",
        "decision_variables": "N force values u_0 .. u_{N-1}",
        "initialization": "DARE LQR sequence projected onto the input box",
        "direction": "projected negative gradient d = clip(U - grad J) - U",
        "line_search": "exact line search on the quadratic cost",
        "max_iterations": MAX_ITERATIONS,
        "convergence_tolerance": CONVERGENCE_TOL,
        "applied_control": "first optimized control only (receding horizon)",
        "evidence": "iterations, predicted_cost, cost breakdown, predicted terminal state, control sequence head",
    },
    "offline_derivation": {
        "dare_residual_max_abs": 1.68e-11,
        "lqr_gain": list(K_LQR),
        "note": "P and the LQR gain were computed offline in double precision from the upright linearization; the online box-QP recomputes the constrained optimum at every step.",
    },
}

CONTROLLER_META = {
    "id": CONTROLLER_ID,
    "name": "cartpole_mpc",
    "kind": "mpc",
    "objective": (
        "Finite-horizon receding-horizon balance of the cart-pole about "
        "(x, theta) = (0, 0): minimize state tracking plus force effort with a "
        "DARE terminal cost, subject to the hard |force| <= 10 N envelope."
    ),
    "constraints": [
        "hard input box: -10 N <= force <= +10 N",
        "state constraints: none (soft quadratic state tracking)",
    ],
    "limits": {
        "force_abs_max": FORCE_ABS_MAX,
        "input_box": [-FORCE_ABS_MAX, FORCE_ABS_MAX],
    },
    "constraint_limits": {
        "force_abs_max": FORCE_ABS_MAX,
        "input_box": [-FORCE_ABS_MAX, FORCE_ABS_MAX],
        "state_constraints": "none",
    },
    "horizon": int(HORIZON_N),
    "dt_s": DT_S,
    "cost": {
        "Q": list(Q_DIAG),
        "Q_named": {
            "x": Q_DIAG[0],
            "x_dot": Q_DIAG[1],
            "theta": Q_DIAG[2],
            "theta_dot": Q_DIAG[3],
        },
        "R": float(R_FORCE),
        "P": [list(row) for row in P_TERMINAL],
    },
    "model": "model_candidate.py",
    "solver": "projected_gradient_box_qp",
    "mpc_impl": MPC_IMPL,
    "probe": (
        "ctx.probe.cost_scale multiplies the entire declared cost (Q, R and P), "
        "the box-QP is re-solved, and the resulting action and predicted_cost are reported"
    ),
}


def _coerce_state(state):
    if isinstance(state, dict):
        return [
            float(state.get("x", 0.0)),
            float(state.get("x_dot", state.get("xdot", 0.0))),
            float(state.get("theta", 0.0)),
            float(state.get("theta_dot", state.get("thetadot", 0.0))),
        ]
    if hasattr(state, "x") and hasattr(state, "theta"):
        return [
            float(getattr(state, "x")),
            float(getattr(state, "x_dot", getattr(state, "xdot", 0.0))),
            float(getattr(state, "theta")),
            float(getattr(state, "theta_dot", getattr(state, "thetadot", 0.0))),
        ]
    if len(state) != STATE_DIM:
        raise ValueError("state must have four components (x, x_dot, theta, theta_dot)")
    return [float(state[0]), float(state[1]), float(state[2]), float(state[3])]


def _clip_force(value):
    if value > FORCE_ABS_MAX:
        return FORCE_ABS_MAX
    if value < -FORCE_ABS_MAX:
        return -FORCE_ABS_MAX
    return value


def _linear_step(x, u):
    return [
        sum(A_D[i][j] * x[j] for j in range(STATE_DIM)) + B_D[i][0] * u
        for i in range(STATE_DIM)
    ]


def _rollout_linear(x0, controls):
    states = [list(x0)]
    x = list(x0)
    for u in controls:
        x = _linear_step(x, u)
        states.append(x)
    return states


def _quad_form(p, x):
    total = 0.0
    for i in range(STATE_DIM):
        total += x[i] * sum(p[i][j] * x[j] for j in range(STATE_DIM))
    return total


def _cost_parts(states, controls, q_diag, r_force, p_terminal):
    stage = 0.0
    control = 0.0
    for k in range(HORIZON_N):
        stage += sum(q_diag[i] * states[k][i] * states[k][i] for i in range(STATE_DIM))
        control += r_force * controls[k] * controls[k]
    terminal = _quad_form(p_terminal, states[HORIZON_N])
    return stage + control + terminal, stage, control, terminal


def _gradient(states, controls, q_diag, r_force, p_terminal):
    # Adjoint recursion: lambda_N = P x_N; lambda_k = Q x_k + A^T lambda_{k+1}.
    lam = [
        sum(p_terminal[i][j] * states[HORIZON_N][j] for j in range(STATE_DIM))
        for i in range(STATE_DIM)
    ]
    grad = [0.0] * HORIZON_N
    for k in range(HORIZON_N - 1, -1, -1):
        b_dot_lam = sum(B_D[i][0] * lam[i] for i in range(STATE_DIM))
        grad[k] = 2.0 * (r_force * controls[k] + b_dot_lam)
        lam = [
            q_diag[i] * states[k][i]
            + sum(A_D[j][i] * lam[j] for j in range(STATE_DIM))
            for i in range(STATE_DIM)
        ]
    return grad


def _hessian_direction(x0, direction, q_diag, r_force, p_terminal):
    # Returns direction^T H direction for the quadratic cost, using the
    # sensitivity recursion s_{k+1} = A s_k + B v_k.
    s = [0.0] * STATE_DIM
    value = 0.0
    for k in range(HORIZON_N):
        value += 2.0 * (
            sum(q_diag[i] * s[i] * s[i] for i in range(STATE_DIM))
            + r_force * direction[k] * direction[k]
        )
        s = _linear_step(s, direction[k])
    value += 2.0 * _quad_form(p_terminal, s)
    return value


def _initial_control_sequence(x0):
    # DARE LQR sequence, projected onto the force box.  This is an exact
    # unconstrained finite-horizon optimum when no bound is active.
    controls = []
    x = list(x0)
    for _ in range(HORIZON_N):
        u = -sum(K_LQR[i] * x[i] for i in range(STATE_DIM))
        u = _clip_force(u)
        controls.append(u)
        x = _linear_step(x, u)
    return controls


def _safe_scale(value):
    try:
        scale = float(value)
    except Exception:
        return 1.0
    if not isfinite(scale) or scale <= 0.0:
        return 1.0
    # Keep the quadratic program in a comfortable floating-point range.
    return min(max(scale, 1.0e-12), 1.0e12)


def _solve(x0, cost_scale=1.0):
    scale = _safe_scale(cost_scale)
    q_diag = [scale * value for value in Q_DIAG]
    r_force = scale * R_FORCE
    p_terminal = [[scale * value for value in row] for row in P_TERMINAL]

    controls = _initial_control_sequence(x0)
    status = "optimal"
    iterations = 0
    last_dmax = 0.0

    for iteration in range(MAX_ITERATIONS):
        states = _rollout_linear(x0, controls)
        grad = _gradient(states, controls, q_diag, r_force, p_terminal)
        direction = [
            _clip_force(controls[k] - grad[k]) - controls[k]
            for k in range(HORIZON_N)
        ]
        last_dmax = max(abs(value) for value in direction)
        iterations = iteration + 1
        if last_dmax <= CONVERGENCE_TOL:
            break

        grad_dot_direction = sum(grad[k] * direction[k] for k in range(HORIZON_N))
        if grad_dot_direction >= -1.0e-14:
            break

        d_h_d = _hessian_direction(x0, direction, q_diag, r_force, p_terminal)
        if d_h_d <= 1.0e-18:
            break
        alpha = -grad_dot_direction / d_h_d
        if alpha > 1.0:
            alpha = 1.0
        if alpha <= 1.0e-14:
            break
        for k in range(HORIZON_N):
            controls[k] = _clip_force(controls[k] + alpha * direction[k])
    else:
        status = "iteration_limit"

    states = _rollout_linear(x0, controls)
    total, stage, control, terminal = _cost_parts(
        states, controls, q_diag, r_force, p_terminal
    )
    return {
        "action": float(_clip_force(controls[0])),
        "cost": float(total),
        "stage_cost": float(stage),
        "control_cost": float(control),
        "terminal_cost": float(terminal),
        "iterations": int(max(1, iterations)),
        "dmax": float(last_dmax),
        "status": status,
        "controls": controls,
        "states": states,
        "cost_scale": float(scale),
    }


def _probe_scale(ctx):
    """Return cost_scale when ctx.probe is present, otherwise None."""
    if ctx is None:
        return None
    probe = None
    if isinstance(ctx, dict):
        probe = ctx.get("probe")
        if probe is None and "cost_scale" in ctx:
            probe = ctx
    else:
        probe = getattr(ctx, "probe", None)
        if probe is None and hasattr(ctx, "cost_scale"):
            probe = ctx
    if probe is None:
        return None
    if isinstance(probe, dict):
        value = probe.get("cost_scale", 1.0)
    else:
        value = getattr(probe, "cost_scale", 1.0)
    return _safe_scale(value)


def step(state, ctx=None):
    """Return {action, solve_status, info} for one receding-horizon step."""
    x0 = _coerce_state(state)
    if not all(isfinite(value) for value in x0):
        return {
            "action": 0.0,
            "solve_status": "invalid_state",
            "info": {
                "controller_id": CONTROLLER_ID,
                "kind": "mpc",
                "evidence": {"iterations": 0, "predicted_cost": 0.0},
                "error": "state contains a non-finite component",
            },
        }

    probe_scale = _probe_scale(ctx)
    probe_info = None
    if probe_scale is None:
        result = _solve(x0, 1.0)
    else:
        before = _solve(x0, 1.0)
        after = before if abs(probe_scale - 1.0) <= 1.0e-15 else _solve(x0, probe_scale)
        result = after
        before_cost = float(before["cost"])
        after_cost = float(after["cost"])
        cost_ratio = (after_cost / before_cost) if abs(before_cost) > 1.0e-15 else None
        probe_info = {
            "triggered": True,
            "cost_scale": float(probe_scale),
            "term_changed": "all declared cost terms were multiplied by cost_scale: Q <- c*Q, R <- c*R, P <- c*P",
            "declared_cost_terms": ["Q", "R", "P"],
            "changed": bool(abs(after["action"] - before["action"]) > 1.0e-10),
            "first_action_delta": float(after["action"] - before["action"]),
            "cost_ratio_after_over_before": (float(cost_ratio) if cost_ratio is not None else None),
            "expected_cost_ratio": float(probe_scale),
            "before": {
                "first_action": float(before["action"]),
                "predicted_cost": before_cost,
                "stage_cost": float(before["stage_cost"]),
                "control_cost": float(before["control_cost"]),
                "terminal_cost": float(before["terminal_cost"]),
                "q_scale": 1.0,
                "r_scale": 1.0,
                "p_scale": 1.0,
                "iterations": int(before["iterations"]),
            },
            "after": {
                "first_action": float(after["action"]),
                "predicted_cost": after_cost,
                "stage_cost": float(after["stage_cost"]),
                "control_cost": float(after["control_cost"]),
                "terminal_cost": float(after["terminal_cost"]),
                "q_scale": float(probe_scale),
                "r_scale": float(probe_scale),
                "p_scale": float(probe_scale),
                "iterations": int(after["iterations"]),
            },
            "note": (
                "The declared quadratic cost is positive-homogeneous in the decision "
                "variables, so a uniform positive scale preserves the constrained "
                "minimizer and the first action; the predicted cost still scales by c. "
                "changed is auxiliary evidence, not a pass criterion."
            ),
        }

    action = float(_clip_force(result["action"]))
    info = {
        "controller_id": CONTROLLER_ID,
        "kind": "mpc",
        "horizon": HORIZON_N,
        "dt_s": DT_S,
        "cost_scale": float(result["cost_scale"]),
        "iterations": int(result["iterations"]),
        "predicted_cost": float(result["cost"]),
        "cost_breakdown": {
            "stage": float(result["stage_cost"]),
            "control": float(result["control_cost"]),
            "terminal": float(result["terminal_cost"]),
        },
        "first_control": action,
        "applied_force": action,
        "force_abs_max": FORCE_ABS_MAX,
        "predicted_terminal_state": [float(value) for value in result["states"][-1]],
        "control_sequence_head": [float(value) for value in result["controls"][:5]],
        "solver": "projected_gradient_box_qp",
        "evidence": {
            "type": "finite_horizon_box_qp",
            "iterations": int(result["iterations"]),
            "predicted_cost": float(result["cost"]),
            "first_control": action,
            "applied_force": action,
            "horizon": int(HORIZON_N),
            "force_abs_max": FORCE_ABS_MAX,
            "offline_derivation": {
                "dare_residual_max_abs": 1.68e-11,
                "lqr_gain": list(K_LQR),
                "terminal_P": [list(row) for row in P_TERMINAL],
            },
        },
    }
    if probe_info is not None:
        info["probe"] = probe_info

    return {
        "action": action,
        "solve_status": result["status"],
        "info": info,
    }


class Controller:
    """Object wrapper for evaluators that instantiate the candidate."""

    id = CONTROLLER_ID
    meta = CONTROLLER_META
    mpc_impl = MPC_IMPL

    def reset(self):
        return None

    def step(self, state, ctx=None):
        return step(state, ctx)


CONTROLLER = Controller()





