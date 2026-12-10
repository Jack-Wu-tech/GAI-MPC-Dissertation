"""G3 candidate model: single cart-pole with a point-mass pole and cart friction.

State order is fixed by the public contract:
    s = (x, x_dot, theta, theta_dot)
with x in m, x_dot in m/s, theta in rad measured from upright, and
theta_dot in rad/s.  The single input is a horizontal cart force in N.

The continuous equations are integrated with classical RK4 at dt = 0.02 s.
This module is deliberately dependency-free (standard library only) so the
candidate can be imported in a minimal evaluator environment.
"""

from math import cos, isfinite, sin

MODEL_ID = "g3_cartpole_point_mass_rk4_v2"

DT_S = 0.02
CART_MASS = 1.0
POLE_MASS = 0.1
POLE_LENGTH = 0.5          # point-mass distance from the cart pivot
GRAVITY = 9.81
CART_FRICTION = 0.02       # viscous cart damping, N per (m/s)

MODEL_META = {
    "id": MODEL_ID,
    "name": "single cart-pole, point-mass pole, viscous cart friction, RK4",
    "state_order": ["x", "x_dot", "theta", "theta_dot"],
    "state_units": ["m", "m/s", "rad", "rad/s"],
    "units": {"state": ["m", "m/s", "rad", "rad/s"], "input": "N", "force": "N"},
    "state_definition": "x is cart position; theta is pole angle from upright",
    "input": {
        "name": "force",
        "symbol": "u",
        "units": "N",
        "envelope_abs_max": 10.0,
    },
    "parameters": {
        "cart_mass_kg": CART_MASS,
        "pole_mass_kg": POLE_MASS,
        "pole_length_m": POLE_LENGTH,
        "gravity_m_per_s2": GRAVITY,
        "cart_friction_N_per_m_per_s": CART_FRICTION,
    },
    "equations": [
        "D = M + m*sin(theta)^2",
        "x_ddot = (force - b*x_dot - m*g*sin(theta)*cos(theta) + m*l*theta_dot^2*sin(theta)) / D",
        "theta_ddot = (g*sin(theta) - x_ddot*cos(theta)) / l",
        "friction = -b*x_dot (viscous cart damping; no pole-joint damping)",
    ],
    "inertia_model": "point mass at distance pole_length from the cart pivot",
    "discretization": {
        "method": "classical fourth-order Runge-Kutta (RK4)",
        "dt_s": DT_S,
        "steps_per_second": 1.0 / DT_S,
    },
    "sign_convention": "positive force accelerates the cart in +x; positive theta is a pole tilt away from upright",
    "rollout_semantics": "rollout(state, forces) returns [s0, s1, ..., sN], includes the initial state, N = len(forces)",
}


def _coerce_state(state):
    """Return a four-element float list from tuple/list/array/dict state."""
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
    if len(state) != 4:
        raise ValueError("state must have four components (x, x_dot, theta, theta_dot)")
    return [float(state[0]), float(state[1]), float(state[2]), float(state[3])]


def _derivatives(y, force):
    """Continuous-time cart-pole derivative for state y and scalar force."""
    x, x_dot, theta, theta_dot = y
    del x  # position does not appear in the point-mass acceleration equations
    s = sin(theta)
    c = cos(theta)
    denom = CART_MASS + POLE_MASS * s * s
    x_ddot = (
        force
        - CART_FRICTION * x_dot
        - POLE_MASS * GRAVITY * s * c
        + POLE_MASS * POLE_LENGTH * theta_dot * theta_dot * s
    ) / denom
    theta_ddot = (GRAVITY * s - x_ddot * c) / POLE_LENGTH
    return [x_dot, x_ddot, theta_dot, theta_ddot]


def derivatives(state, force):
    """Public continuous-time derivative helper (useful for inspection)."""
    return _derivatives(_coerce_state(state), float(force))


def predict_step(state, force):
    """Advance one dt with RK4 and return [x, x_dot, theta, theta_dot]."""
    y = _coerce_state(state)
    u = float(force)
    k1 = _derivatives(y, u)
    y2 = [y[i] + 0.5 * DT_S * k1[i] for i in range(4)]
    k2 = _derivatives(y2, u)
    y3 = [y[i] + 0.5 * DT_S * k2[i] for i in range(4)]
    k3 = _derivatives(y3, u)
    y4 = [y[i] + DT_S * k3[i] for i in range(4)]
    k4 = _derivatives(y4, u)
    return [
        y[i] + (DT_S / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
        for i in range(4)
    ]


def rollout(state, forces):
    """Return [s0, s1, ..., sN] for the supplied force sequence."""
    current = _coerce_state(state)
    trajectory = [list(current)]
    for force in forces:
        current = predict_step(current, force)
        trajectory.append(list(current))
    return trajectory


class CartPoleModel:
    """Small object wrapper for evaluators that prefer a model instance."""

    id = MODEL_ID
    meta = MODEL_META
    dt_s = DT_S

    def predict_step(self, state, force):
        return predict_step(state, force)

    def rollout(self, state, forces):
        return rollout(state, forces)

    def derivatives(self, state, force):
        return derivatives(state, force)


MODEL = CartPoleModel()


