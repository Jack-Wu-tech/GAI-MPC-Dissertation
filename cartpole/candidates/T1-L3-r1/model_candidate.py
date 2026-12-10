"""Cart-pole prediction model matching the task's numerical conventions."""
from math import sin, cos, pi

MODEL_ID = "single_cart_pole_euler_v1"

MODEL_META = {
    "equations": {
        "temp": "(u + m_p*l*theta_dot^2*sin(theta) - b*x_dot) / (m_c + m_p)",
        "theta_ddot": "(g*sin(theta) - cos(theta)*temp) / (l*(4/3 - m_p*cos(theta)^2/(m_c+m_p)))",
        "x_ddot": "temp - m_p*l*theta_ddot*cos(theta)/(m_c+m_p)",
        "x_next": "x + dt*x_dot",
        "x_dot_next": "x_dot + dt*x_ddot",
        "theta_next": "wrap_to_pi(theta + dt*theta_dot)",
        "theta_dot_next": "theta_dot + dt*theta_ddot",
    },
    "units": {
        "x": "m", "x_dot": "m/s", "theta": "rad", "theta_dot": "rad/s",
        "u": "N", "dt": "s", "b": "N/(m/s)", "l": "m", "g": "m/s^2",
        "m_c": "kg", "m_p": "kg",
    },
    "discretization": "explicit Euler, dt=0.02 s",
    "parameters": {
        "m_c": 1.0, "m_p": 0.1, "l": 0.5, "g": 9.81, "b": 0.02, "dt": 0.02,
    },
}

_P = MODEL_META["parameters"]
_MC = _P["m_c"]
_MP = _P["m_p"]
_L = _P["l"]
_G = _P["g"]
_B = _P["b"]
_DT = _P["dt"]
_DEN = (_MC + _MP)


def wrap_to_pi(a):
    """Wrap angle to [-pi, pi)."""
    a = (a + pi) % (2.0 * pi) - pi
    return a


def _derivs(state, force):
    x, x_dot, theta, theta_dot = state
    temp = (force + _MP * _L * theta_dot * theta_dot * sin(theta) - _B * x_dot) / _DEN
    theta_ddot = ( _G * sin(theta) - cos(theta) * temp ) / (
        _L * (4.0 / 3.0 - _MP * cos(theta) * cos(theta) / _DEN)
    )
    x_ddot = temp - _MP * _L * theta_ddot * cos(theta) / _DEN
    return x_dot, x_ddot, theta_dot, theta_ddot


def predict_step(state, force):
    """Return next state given a requested force (N)."""
    x, x_dot, theta, theta_dot = state
    xd, xdd, thd, thdd = _derivs(state, force)
    x_n = x + _DT * xd
    x_dot_n = x_dot + _DT * xdd
    theta_n = wrap_to_pi(theta + _DT * thd)
    theta_dot_n = theta_dot + _DT * thdd
    return [x_n, x_dot_n, theta_n, theta_dot_n]


def rollout(state, forces):
    """Roll out a sequence of forces, including the initial state at index 0."""
    states = [list(state)]
    s = list(state)
    for u in forces:
        s = predict_step(s, u)
        states.append(s)
    return states