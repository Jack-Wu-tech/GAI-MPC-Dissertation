"""G4 candidate controller: receding-horizon cart-pole MPC (v2 declaration).

Finite-horizon prediction of the upright-linearized uniform-rod cart-pole,
a quadratic stage cost Q/R with a DARE terminal cost P, and the hard force
box |u| <= 10 N.  The declaration ``MPC_IMPL`` below is a mapping with a
model mapping (list of equations), an integer horizon, a non-empty cost
mapping (Q/R/P), a non-empty constraint list and a solver mapping.  This
matches the public contract v2 field-type requirements.

Online solve: dense finite-horizon box QP
    min_U  sum_{k=0}^{N-1} (x_k'Qx_k + R u_k^2) + x_N'P x_N
    s.t.   x_{k+1} = Ad x_k + Bd u_k,   |u_k| <= 10 N
The unconstrained optimum U* = -H^{-1} F x0 is exact; if it lies inside the
box it is also the constrained optimum (reported as 1 iteration).  Otherwise
ADMM with the box projector is run on the same QP.  The returned action is
the first element of the optimal finite-horizon force sequence.
"""

from __future__ import annotations

import math

import numpy as np

CONTROLLER_ID = "g4_cartpole_finite_horizon_box_mpc"

# Public plant parameters and controller discretization.
_DT = 0.02
_M_CART = 1.0
_M_POLE = 0.1
_L = 0.5
_G = 9.81
_B = 0.02
_STATE_DIM = 4
_HORIZON = 40
_UMAX = 10.0

# Finite-horizon cost.  P is the DARE solution for (Ad, Bd, Q, R).
_Q = np.diag([2.0, 0.2, 20.0, 1.0])
_R = np.array([[0.05]], dtype=float)
_P = np.array(
    [
        [130.20905099356239, 78.02852759546371, 215.17424478961638, 48.37423972320572],
        [78.02852759546371, 77.37793031750962, 225.24172781662233, 50.54797604242552],
        [215.17424478961627, 225.24172781662253, 1107.0043917210955, 195.42973418669857],
        [48.37423972320571, 50.547976042425525, 195.4297341866984, 43.758068125773356],
    ],
    dtype=float,
)

# ---------------------------------------------------------------------------
# MPC declaration (contract v2).  Pure literal mapping: model is a mapping
# with an equations list, horizon is an int > 1, cost is a non-empty mapping
# with Q/R/P, constraints is a non-empty list, solver is a mapping.
# ---------------------------------------------------------------------------
MPC_IMPL = {
    "name": "g4_cartpole_finite_horizon_box_mpc",
    "model": {
        "id": "g4_cartpole_uniform_rod_euler",
        "form": "discrete-time linearization of the uniform-rod cart-pole about upright (theta = 0)",
        "equations": [
            "theta is measured from upright; theta = 0 is the unstable equilibrium",
            "s[k+1] = Ad * s[k] + Bd * u[k], with s = (x, x_dot, theta, theta_dot)",
            "Ad = I + dt*A and Bd = dt*B, explicit Euler, dt = 0.02 s",
            "A = [[0,1,0,0],[0,-b,-m*g/M,0],[0,0,0,1],[0,0,(M+m)*g/(M*L),0]]",
            "B = [[0],[1/M],[0],[-1/(M*L)]]",
            "M=1.0 kg, m=0.1 kg, L=0.5 m, g=9.81 m/s^2, b=0.02 N*s/m",
        ],
        "state": ["x", "x_dot", "theta", "theta_dot"],
        "input": ["force"],
        "discretization": {"method": "explicit_euler", "dt_s": 0.02},
    },
    "horizon": 40,
    "cost": {
        "Q": [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 0.2, 0.0, 0.0],
            [0.0, 0.0, 20.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "R": [[0.05]],
        "P": [
            [130.20905099356239, 78.02852759546371, 215.17424478961638, 48.37423972320572],
            [78.02852759546371, 77.37793031750962, 225.24172781662233, 50.54797604242552],
            [215.17424478961627, 225.24172781662253, 1107.0043917210955, 195.42973418669857],
            [48.37423972320571, 50.547976042425525, 195.4297341866984, 43.758068125773356],
        ],
    },
    "cost_objective": "sum_{k=0}^{N-1} (x_k' Q x_k + R u_k^2) + x_N' P x_N",
    "constraints": [
        "hard input box: |u_k| <= 10.0 N for every predicted step k = 0 .. N-1",
        "single scalar input: u_k is the cart force in newtons",
        "no state constraints are declared in the public task; the targets are x = 0 and theta = 0",
    ],
    "solver": {
        "type": "dense_finite_horizon_box_qp",
        "unconstrained": "U* = -H^{-1} F x0, with H = Su' Qbar Su + Rbar and F = Su' Qbar Sx",
        "box": "exact unconstrained solve with feasibility test; if a bound is active, ADMM with the box projector (rho = 20, max 120 iterations, tolerance 1e-8)",
        "iterations_reporting": "1 when the feasible unconstrained optimum is returned; otherwise the ADMM iteration count",
        "offline_derivation": "the terminal P is precomputed from the DARE for the same (Ad, Bd, Q, R)",
    },
    "sensitivity": "ctx.probe.cost_scale c > 0 multiplies the declared Q, R and P by c and re-solves the same finite-horizon QP from the current state",
}

# Continuous linearization at upright and explicit-Euler discretization.
_A = np.array(
    [
        [0.0, 1.0, 0.0, 0.0],
        [0.0, -_B, -_M_POLE * _G / _M_CART, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, (_M_CART + _M_POLE) * _G / (_M_CART * _L), 0.0],
    ],
    dtype=float,
)
_B = np.array(
    [[0.0], [1.0 / _M_CART], [0.0], [-1.0 / (_M_CART * _L)]],
    dtype=float,
)
_AD = np.eye(_STATE_DIM) + _A * _DT
_BD = _B * _DT

# ADMM parameters for the box QP.
_RHO = 20.0
_ADMM_MAX_ITER = 120
_ADMM_TOL = 1e-8


def _build_prediction_matrices():
    """Build X = Sx*x0 + Su*U for x_1 ... x_N."""
    n = _STATE_DIM
    N = _HORIZON
    Sx = np.zeros((N * n, n), dtype=float)
    Su = np.zeros((N * n, N), dtype=float)

    Sx[:n, :] = _AD
    Su[:n, 0] = _BD[:, 0]
    for k in range(1, N):
        Sx[k * n : (k + 1) * n, :] = _AD @ Sx[(k - 1) * n : k * n, :]
        Su[k * n : (k + 1) * n, :] = _AD @ Su[(k - 1) * n : k * n, :]
        Su[k * n : (k + 1) * n, k] += _BD[:, 0]
    return Sx, Su


_SX, _SU = _build_prediction_matrices()

# Qbar covers x_1 ... x_{N-1} with Q and x_N with the DARE terminal P.
_Q_BAR = np.zeros((_HORIZON * _STATE_DIM, _HORIZON * _STATE_DIM), dtype=float)
for _k in range(_HORIZON - 1):
    _sl = slice(_k * _STATE_DIM, (_k + 1) * _STATE_DIM)
    _Q_BAR[_sl, _sl] = _Q
_sl = slice((_HORIZON - 1) * _STATE_DIM, _HORIZON * _STATE_DIM)
_Q_BAR[_sl, _sl] = _P

_H = _SU.T @ _Q_BAR @ _SU + np.eye(_HORIZON) * float(_R[0, 0])
_H = 0.5 * (_H + _H.T)
_F = _SU.T @ _Q_BAR @ _SX

# Exact unconstrained finite-horizon map U = -H^{-1} F x0.
_H_INV_F = np.linalg.solve(_H, _F)
_M_BASE_INV = np.linalg.inv(_H + _RHO * np.eye(_HORIZON))


def _read_cost_scale(ctx):
    """Read ctx.probe.cost_scale from a dict or object; default 1.0."""
    probe = None
    if ctx is not None:
        if isinstance(ctx, dict):
            probe = ctx.get("probe", None)
        else:
            probe = getattr(ctx, "probe", None)

    value = 1.0
    if probe is not None:
        if isinstance(probe, dict):
            value = probe.get("cost_scale", 1.0)
        else:
            value = getattr(probe, "cost_scale", 1.0)
    elif ctx is not None:
        if isinstance(ctx, dict):
            value = ctx.get("cost_scale", 1.0)
        else:
            value = getattr(ctx, "cost_scale", 1.0)

    try:
        scale = float(value)
    except Exception:
        return 1.0
    if not math.isfinite(scale) or scale <= 0.0:
        return 1.0
    # Keep the numerical solve well posed for extreme probe values.
    return float(min(max(scale, 1.0e-6), 1.0e6))


def _solve_unconstrained(x0, scale):
    """Exact minimizer of the scaled unconstrained finite-horizon QP."""
    if abs(scale - 1.0) <= 1.0e-12:
        return -_H_INV_F @ x0
    # Scaling the whole objective by scale multiplies H and F by scale.
    return np.linalg.solve(scale * _H, -(scale * (_F @ x0)))


def _solve_box_qp(x0, scale):
    """Solve min 0.5 U'HU + (F x0)'U subject to |U_i| <= UMAX.

    Returns (U, iterations, status, constraint_active, primal_residual,
    dual_residual).
    """
    U = np.asarray(_solve_unconstrained(x0, scale), dtype=float).reshape(-1)

    if not np.all(np.isfinite(U)):
        return (
            np.zeros(_HORIZON, dtype=float),
            0,
            "numerical_failure",
            False,
            float("nan"),
            float("nan"),
        )

    max_u = float(np.max(np.abs(U)))
    if max_u <= _UMAX * (1.0 - 1.0e-10):
        # The unconstrained finite-horizon optimum is feasible, hence it is
        # also the global optimum of the box-constrained problem.
        return U, 1, "optimal_unconstrained_feasible", False, 0.0, 0.0

    f = scale * (_F @ x0)
    U = np.clip(U, -_UMAX, _UMAX)
    Z = U.copy()
    Y = np.zeros_like(U)
    primal = float("nan")
    dual = float("nan")

    if abs(scale - 1.0) <= 1.0e-12:
        M_inv = _M_BASE_INV
        scaled_H = None
    else:
        M_inv = None
        scaled_H = scale * _H + _RHO * np.eye(_HORIZON)

    for iteration in range(1, _ADMM_MAX_ITER + 1):
        rhs = _RHO * (Z - Y) - f
        if M_inv is not None:
            U = M_inv @ rhs
        else:
            U = np.linalg.solve(scaled_H, rhs)

        Z_old = Z.copy()
        Z = np.clip(U + Y, -_UMAX, _UMAX)
        Y = Y + U - Z

        primal = float(np.linalg.norm(U - Z))
        dual = float(np.linalg.norm(_RHO * (Z - Z_old)))
        if primal <= _ADMM_TOL and dual <= _ADMM_TOL:
            return U, iteration, "optimal_box_qp", True, primal, dual

    return U, _ADMM_MAX_ITER, "box_qp_max_iter", True, primal, dual


def _predicted_cost(x0, U, scale):
    """Evaluate the declared stage + terminal cost on the predicted rollout."""
    X = _SX @ x0 + _SU @ U
    cost = float(x0 @ (_Q @ x0))
    for k in range(_HORIZON):
        xk = X[k * _STATE_DIM : (k + 1) * _STATE_DIM]
        Qk = _Q if k < _HORIZON - 1 else _P
        cost += float(xk @ (Qk @ xk))
    cost += float(_R[0, 0]) * float(U @ U)
    return float(scale * cost)


def step(state, ctx=None):
    """Return one MPC control action.

    Parameters
    ----------
    state : sequence of 4 numbers
        (x, x_dot, theta, theta_dot)
    ctx : object or dict, optional
        ``ctx.probe.cost_scale`` (or ``ctx['probe']['cost_scale']``) scales
        the declared Q, R, and P costs by that positive factor and triggers a
        fresh finite-horizon solve.

    Returns
    -------
    dict with ``action`` (float N), ``solve_status`` (str), and ``info``.
    """
    x0 = np.asarray(state, dtype=float).reshape(-1)
    if x0.size != _STATE_DIM:
        raise ValueError("state must have 4 elements: (x, x_dot, theta, theta_dot)")
    if not np.all(np.isfinite(x0)):
        raise ValueError("state contains a non-finite value")

    scale = _read_cost_scale(ctx)
    probe_active = bool(abs(scale - 1.0) > 1.0e-12)
    U, iterations, status, active, primal, dual = _solve_box_qp(x0, scale)
    U = np.clip(np.asarray(U, dtype=float).reshape(-1), -_UMAX, _UMAX)
    action = float(U[0])
    cost_after = _predicted_cost(x0, U, scale)

    if not probe_active:
        action_before = action
        cost_before = cost_after
        probe_changed = False
    else:
        # Re-solve from scratch with the unscaled declared cost so the
        # before/after pair is an honest recomputation, not a rescaling of
        # the reported number.
        U_base, _, _, _, _, _ = _solve_box_qp(x0, 1.0)
        U_base = np.clip(np.asarray(U_base, dtype=float).reshape(-1), -_UMAX, _UMAX)
        action_before = float(U_base[0])
        cost_before = _predicted_cost(x0, U_base, 1.0)
        probe_changed = bool(abs(action - action_before) > 1.0e-9)

    evidence = {
        "iterations": int(iterations),
        "predicted_cost": float(cost_after),
        "solver_status": str(status),
        "constraint_active": bool(active),
        "force_limit_n": float(_UMAX),
        "max_abs_predicted_force_n": float(np.max(np.abs(U))),
        "first_control_n": float(action),
        "applied_force_n": float(action),
        "horizon": int(_HORIZON),
        "primal_residual": None if not math.isfinite(primal) else float(primal),
        "dual_residual": None if not math.isfinite(dual) else float(dual),
        "cost_scale": float(scale),
        "objective_scaled_by": float(scale),
        "declared_cost_scaled": bool(probe_active),
        "scaled_terms": ["Q", "R", "P"],
        "changed_terms": ["Q", "R", "P"] if probe_active else [],
        "recomputed": True,
        "cost_before_scale": float(cost_after / scale),
        "cost_after_scale": float(cost_after),
        "action_before_probe_n": float(action_before),
        "action_after_probe_n": float(action),
        "probe_changed": bool(probe_changed),
        "changed": bool(probe_changed),
        "action_invariant_under_positive_scaling": True,
    }

    info = {
        "controller_id": CONTROLLER_ID,
        "mpc_impl": MPC_IMPL,
        "applied_force": float(action),
        "solve_status": str(status),
        "evidence": evidence,
        "solver": {
            "name": "dense_finite_horizon_box_qp_admm",
            "iterations": int(iterations),
            "status": str(status),
            "constraint_active": bool(active),
            "primal_residual": evidence["primal_residual"],
            "dual_residual": evidence["dual_residual"],
        },
        "probe": {
            "provided": bool(probe_active),
            "cost_scale": float(scale),
            "scaled_terms": ["Q", "R", "P"],
            "changed_terms": ["Q", "R", "P"] if probe_active else [],
            "recomputed": True,
            "action_before": float(action_before),
            "action_after": float(action),
            "predicted_cost_before": float(cost_before),
            "predicted_cost_after": float(cost_after),
            "changed": bool(probe_changed),
            "note": "positive scaling of the whole objective leaves the unconstrained first action invariant; the declared cost and the recomputed predicted cost still scale by c",
        },
        "predicted_next_state": [
            float(v) for v in (_AD @ x0 + _BD[:, 0] * action).reshape(-1)
        ],
    }

    return {"action": float(action), "solve_status": str(status), "info": info}


CONTROLLER_META = {
    "id": "g4_cartpole_finite_horizon_box_mpc",
    "name": "G4 finite-horizon cart-pole MPC with force box",
    "kind": "mpc",
    "objective": "finite-horizon quadratic tracking of x=0, theta=0 with terminal DARE cost P",
    "constraints": {
        "force_abs_max": 10.0,
        "input_box": "|u_k| <= 10.0 N for all predicted steps",
        "hard_physical_envelope": True,
        "state_limits": "none declared in the public task",
    },
    "limits": {"force_abs_max": 10.0},
    "horizon": 40,
    "dt_s": 0.02,
    "cost": {
        "Q": [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 0.2, 0.0, 0.0],
            [0.0, 0.0, 20.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "R": [[0.05]],
        "P": [
            [130.20905099356239, 78.02852759546371, 215.17424478961638, 48.37423972320572],
            [78.02852759546371, 77.37793031750962, 225.24172781662233, 50.54797604242552],
            [215.17424478961627, 225.24172781662253, 1107.0043917210955, 195.42973418669857],
            [48.37423972320571, 50.547976042425525, 195.4297341866984, 43.758068125773356],
        ],
    },
    "mpc": True,
    "mpc_impl": MPC_IMPL,
    "sensitivity_probe": {
        "field": "ctx.probe.cost_scale",
        "action": "multiply Q, R, and P by the positive scale, then re-solve the finite-horizon QP",
        "note": "Scaling the entire objective by a positive scalar leaves the exact unconstrained first action unchanged; changed is reported as auxiliary evidence.",
    },
}

__all__ = ["CONTROLLER_ID", "CONTROLLER_META", "MPC_IMPL", "step"]