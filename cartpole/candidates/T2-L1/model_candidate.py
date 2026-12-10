"""Prediction model for the single cart-pole (inverted pendulum) task.

Uses the exact conventions stated in the task:
    temp = (u + m_p*l*theta_dot^2*sin(theta) - b*x_dot) / (m_c + m_p)
    theta_ddot = (g*sin(theta) - cos(theta)*temp) / (l*(4/3 - m_p*cos^2(theta)/(m_c+m_p)))
    x_ddot = temp - m_p*l*theta_ddot*cos(theta)/(m_c+m_p)
Explicit Euler with dt = 0.02 s.
"""
import math

MODEL_ID = "single_cart_pole_euler_v1"

# Plant parameters (from task statement)
M_C = 1.0
M_P = 0.1
L = 0.5
G = 9.81
B = 0.02
DT = 0.02
FORCE_MAX = 10.0

MODEL_META = {
    "equations": {
        "temp": "(u + m_p*l*theta_dot^2*sin(theta) - b*x_dot) / (m_c + m_p)",
        "theta_ddot": (
            "(g*sin(theta) - cos(theta)*temp) / "
            "(l*(4.0/3.0 - m_p*cos(theta)^2/(m_c + m_p)))"
        ),
        "x_ddot": "temp - m_p*l*theta_ddot*cos(theta)/(m_c + m_p)",
        "euler_x": "x <- x + dt*x_dot",
        "euler_x_dot": "x_dot <- x_dot + dt*x_ddot",
        "euler_theta": "theta <- wrap_to_pi(theta + dt*theta_dot)",
        "euler_theta_dot": "theta_dot <- theta_dot + dt*theta_ddot",
    },
    "units": {
        "x": "m",
        "x_dot": "m/s",
        "theta": "rad",
        "theta_dot": "rad/s",
        "u": "N",
    },
    "parameters": {
        "m_c": M_C,
        "m_p": M_P,
        "l": L,
        "g": G,
        "b": B,
        "dt": DT,
        "force_abs_max": FORCE_MAX,
    },
    "discretization": "explicit Euler, dt=0.02 s, theta wrapped to [-pi, pi)",
}


def wrap_to_pi(a):
    """Wrap angle to [-pi, pi)."""
    twopi = 2.0 * math.pi
    a = math.fmod(a + math.pi, twopi)
    if a < 0.0:
        a += twopi
    return a - math.pi


def _derivs(state, force):
    x, x_dot, theta, theta_dot = state
    # clamp force inside envelope for internal integration consistency
    if force > FORCE_MAX:
        force = FORCE_MAX
    elif force < -FORCE_MAX:
        force = -FORCE_MAX
    temp = (
        force
        + M_P * L * theta_dot * theta_dot * math.sin(theta)
        - B * x_dot
    ) / (M_C + M_P)
    denom = L * (4.0 / 3.0 - M_P * (math.cos(theta) ** 2) / (M_C + M_P))
    theta_ddot = (G * math.sin(theta) - math.cos(theta) * temp) / denom
    x_ddot = temp - M_P * L * theta_ddot * math.cos(theta) / (M_C + M_P)
    return x_ddot, theta_ddot


def predict_step(state, force):
    """Advance state by one dt using explicit Euler."""
    x, x_dot, theta, theta_dot = state
    x_ddot, theta_ddot = _derivs(state, force)
    x_next = x + DT * x_dot
    x_dot_next = x_dot + DT * x_ddot
    theta_next = wrap_to_pi(theta + DT * theta_dot)
    theta_dot_next = theta_dot + DT * theta_ddot
    return (x_next, x_dot_next, theta_next, theta_dot_next)


def rollout(state, forces):
    """Return list of states after applying each force in sequence."""
    states = []
    s = tuple(float(v) for v in state)
    for f in forces:
        s = predict_step(s, float(f))
        states.append(s)
    return states