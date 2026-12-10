"""Cart-pole prediction model using the benchmark's explicit-Euler conventions."""

import math

MODEL_ID = "single_cart_pole_explicit_euler_v1"

MODEL_META = {
    "equations": {
        "temp": "(u + m_p*l*theta_dot^2*sin(theta) - b*x_dot) / (m_c + m_p)",
        "theta_ddot": "(g*sin(theta) - cos(theta)*temp) / (l*(4/3 - m_p*cos(theta)^2/(m_c+m_p)))",
        "x_ddot": "temp - m_p*l*theta_ddot*cos(theta)/(m_c+m_p)",
        "euler_update": [
            "x <- x + dt*x_dot",
            "x_dot <- x_dot + dt*x_ddot",
            "theta <- wrap_to_pi(theta + dt*theta_dot)",
            "theta_dot <- theta_dot + dt*theta_ddot",
        ],
    },
    "units": {
        "x": "m",
        "x_dot": "m/s",
        "theta": "rad",
        "theta_dot": "rad/s",
        "u": "N",
    },
    "discretization": "explicit_euler_dt_0.02",
    "parameters": {
        "cart_mass_m_c": 1.0,
        "pole_mass_m_p": 0.1,
        "pole_length_l": 0.5,
        "gravity_g": 9.81,
        "cart_friction_b": 0.02,
        "dt": 0.02,
    },
    "force_clamp": 10.0,
}

# --- parameters ---
MC = 1.0
MP = 0.1
L = 0.5
G = 9.81
B = 0.02
DT = 0.02
FORCE_MAX = 10.0


def _wrap_to_pi(a):
    # wrap to [-pi, pi)
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _derivatives(state, force):
    x, x_dot, theta, theta_dot = state
    u = force
    if u > FORCE_MAX:
        u = FORCE_MAX
    elif u < -FORCE_MAX:
        u = -FORCE_MAX
    temp = (u + MP * L * theta_dot * theta_dot * math.sin(theta) - B * x_dot) / (MC + MP)
    denom = L * (4.0 / 3.0 - MP * math.cos(theta) ** 2 / (MC + MP))
    theta_ddot = (G * math.sin(theta) - math.cos(theta) * temp) / denom
    x_ddot = temp - MP * L * theta_ddot * math.cos(theta) / (MC + MP)
    return x_dot, x_ddot, theta_dot, theta_ddot


def predict_step(state, force):
    x, x_dot, theta, theta_dot = state
    xd, xdd, thd, thdd = _derivatives(state, force)
    nx = x + DT * xd
    nxd = x_dot + DT * xdd
    nth = _wrap_to_pi(theta + DT * thd)
    nthd = theta_dot + DT * thdd
    return [nx, nxd, nth, nthd]


def rollout(state, forces):
    states = []
    s = list(state)
    for f in forces:
        s = predict_step(s, f)
        states.append(list(s))
    return states