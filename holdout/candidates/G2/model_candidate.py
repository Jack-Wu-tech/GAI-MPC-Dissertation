"""Nonlinear single-cart-pole model for the G2 pendulum generation.

State order is s = (x, x_dot, theta, theta_dot), with theta measured from
upright.  The model is a lumped-parameter cart-pole: the pole mass is treated
as being concentrated at the contract pole length, and a small viscous cart
friction force is included.  Integration is classical RK4 at the contract
sample period dt = 0.02 s.
"""

import numpy as np

MODEL_ID = "g2_single_cart_pole_rk4_v1"

M_CART = 1.0
M_POLE = 0.1
L_POLE = 0.5
GRAVITY = 9.81
CART_FRICTION = 0.02
DT = 0.02
FORCE_ABS_MAX = 10.0

MODEL_META = {
    "id": MODEL_ID,
    "description": "Lumped single-cart-pole, nonlinear RK4 prediction",
    "state_order": ["x", "x_dot", "theta", "theta_dot"],
    "state_units": ["m", "m/s", "rad", "rad/s"],
    "units": {
        "state": ["m", "m/s", "rad", "rad/s"],
        "input": "N",
        "time": "s",
    },
    "state_definition": "x is cart position; theta is pole angle from upright",
    "input": {"name": "force", "units": "N", "force_abs_max": FORCE_ABS_MAX},
    "parameters": {
        "cart_mass": M_CART,
        "pole_mass": M_POLE,
        "pole_length": L_POLE,
        "gravity": GRAVITY,
        "cart_friction": CART_FRICTION,
        "dt_s": DT,
    },
    "equations": {
        "denominator": "M + m - m*cos(theta)^2",
        "x_ddot": "(u - b*x_dot + m*l*sin(theta)*theta_dot^2 - m*g*sin(theta)*cos(theta)) / denominator",
        "theta_ddot": "(g*sin(theta) - x_ddot*cos(theta)) / l",
    },
    "discretization": {
        "method": "classical fourth-order Runge-Kutta",
        "dt_s": DT,
        "force_clip_N": [-FORCE_ABS_MAX, FORCE_ABS_MAX],
    },
    "assumptions": [
        "pole inertia is lumped at the contract pole_length from the pivot",
        "cart friction is modeled as a viscous force -b*x_dot",
        "requested force is clipped to the hard physical envelope for prediction",
    ],
}


def _coerce_state(state) -> np.ndarray:
    """Return a fresh length-4 float vector from common state containers."""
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


def _derivatives(state: np.ndarray, force: float) -> np.ndarray:
    x, x_dot, theta, theta_dot = state
    u = float(np.clip(float(force), -FORCE_ABS_MAX, FORCE_ABS_MAX))

    sin_t = float(np.sin(theta))
    cos_t = float(np.cos(theta))
    den = M_CART + M_POLE - M_POLE * cos_t * cos_t
    if den < 1.0e-9:
        den = 1.0e-9

    x_ddot = (
        u
        - CART_FRICTION * x_dot
        + M_POLE * L_POLE * sin_t * theta_dot * theta_dot
        - M_POLE * GRAVITY * sin_t * cos_t
    ) / den
    theta_ddot = (GRAVITY * sin_t - x_ddot * cos_t) / L_POLE
    return np.array([x_dot, x_ddot, theta_dot, theta_ddot], dtype=float)


def predict_step(state, force):
    """Advance the nonlinear cart-pole model by one contract sample."""
    s = _coerce_state(state)
    u = float(force)

    k1 = _derivatives(s, u)
    k2 = _derivatives(s + 0.5 * DT * k1, u)
    k3 = _derivatives(s + 0.5 * DT * k2, u)
    k4 = _derivatives(s + DT * k3, u)
    return s + (DT / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rollout(state, forces):
    """Roll the nonlinear model forward over a finite force sequence."""
    s = _coerce_state(state)
    fs = np.asarray(forces, dtype=float).reshape(-1)
    out = np.empty((fs.size + 1, 4), dtype=float)
    out[0] = s
    for i, u in enumerate(fs):
        s = predict_step(s, float(u))
        out[i + 1] = s
    return out


