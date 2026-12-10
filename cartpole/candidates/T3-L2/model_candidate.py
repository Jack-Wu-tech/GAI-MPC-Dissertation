"""Nonlinear cart-pole prediction model with explicit Euler discretization.

Model uses the exact nonlinear cart-pole equations from the task statement
with plant parameters hard-coded to the task values. This is the prediction
model used by the MPC controller (and can be used by the plant as well).
"""

MODEL_ID = "single_cart_pole_explicit_euler_v1"

MODEL_META = {
    "equations": {
        "temp": "(u + m_p*l*theta_dot^2*sin(theta) - b*x_dot) / (m_c + m_p)",
        "theta_ddot": "(g*sin(theta) - cos(theta)*temp) / (l*(4/3 - m_p*cos(theta)^2/(m_c+m_p)))",
        "x_ddot": "temp - m_p*l*theta_ddot*cos(theta)/(m_c+m_p)",
        "euler": "x += dt*x_dot; x_dot += dt*x_ddot; theta = wrap_to_pi(theta + dt*theta_dot); theta_dot += dt*theta_ddot",
    },
    "units": {"x": "m", "x_dot": "m/s", "theta": "rad", "theta_dot": "rad/s", "u": "N"},
    "parameters": {
        "m_c": 1.0,
        "m_p": 0.1,
        "l": 0.5,
        "g": 9.81,
        "b": 0.02,
        "dt": 0.02,
    },
    "discretization": "explicit Euler, dt=0.02 s",
    "state_order": ["x", "x_dot", "theta", "theta_dot"],
}

_M_C = 1.0
_M_P = 0.1
_L = 0.5
_G = 9.81
_B = 0.02
_DT = 0.02


def _wrap_to_pi(a):
    import math
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _derivs(state, force, dt=_DT, m_c=_M_C, m_p=_M_P, l=_L, g=_G, b=_B):
    import math
    x, x_dot, theta, theta_dot = state
    u = force
    temp = (u + m_p * l * theta_dot * theta_dot * math.sin(theta) - b * x_dot) / (m_c + m_p)
    denom = l * (4.0 / 3.0 - m_p * math.cos(theta) * math.cos(theta) / (m_c + m_p))
    theta_ddot = (g * math.sin(theta) - math.cos(theta) * temp) / denom
    x_ddot = temp - m_p * l * theta_ddot * math.cos(theta) / (m_c + m_p)
    return x_ddot, theta_ddot


def predict_step(state, force):
    x, x_dot, theta, theta_dot = state
    x_ddot, theta_ddot = _derivs(state, force)
    x_n = x + _DT * x_dot
    x_dot_n = x_dot + _DT * x_ddot
    theta_n = _wrap_to_pi(theta + _DT * theta_dot)
    theta_dot_n = theta_dot + _DT * theta_ddot
    return (x_n, x_dot_n, theta_n, theta_dot_n)


def rollout(state, forces):
    s = tuple(state)
    out = [s]
    for u in forces:
        s = predict_step(s, u)
        out.append(s)
    return out