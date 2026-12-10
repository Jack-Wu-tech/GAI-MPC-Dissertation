MODEL_ID = "single_cart_pole_euler_v1"

MODEL_META = {
    "equations": {
        "temp": "(u + m_p*l*theta_dot^2*sin(theta) - b*x_dot) / (m_c + m_p)",
        "theta_ddot": "(g*sin(theta) - cos(theta)*temp) / (l*(4/3 - m_p*cos(theta)^2/(m_c+m_p)))",
        "x_ddot": "temp - m_p*l*theta_ddot*cos(theta)/(m_c+m_p)",
    },
    "update": {
        "x": "x + dt*x_dot",
        "x_dot": "x_dot + dt*x_ddot",
        "theta": "wrap_to_pi(theta + dt*theta_dot)",
        "theta_dot": "theta_dot + dt*theta_ddot",
    },
    "parameters": {
        "m_c": 1.0,
        "m_p": 0.1,
        "l": 0.5,
        "g": 9.81,
        "b": 0.02,
        "dt": 0.02,
    },
    "units": {
        "x": "m",
        "x_dot": "m/s",
        "theta": "rad",
        "theta_dot": "rad/s",
        "u": "N",
        "dt": "s",
    },
    "discretization": "explicit_euler",
    "notes": "theta measured from upright; u clamped to [-10, 10] N by plant.",
}

M_C = 1.0
M_P = 0.1
L = 0.5
G = 9.81
B = 0.02
DT = 0.02


def _wrap_to_pi(a):
    import math
    while a >= math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def _accel(state, force):
    import math
    x, x_dot, theta, theta_dot = state
    denom_m = M_C + M_P
    temp = (force + M_P * L * theta_dot * theta_dot * math.sin(theta) - B * x_dot) / denom_m
    denom_th = L * (4.0 / 3.0 - M_P * (math.cos(theta) ** 2) / denom_m)
    theta_ddot = (G * math.sin(theta) - math.cos(theta) * temp) / denom_th
    x_ddot = temp - M_P * L * theta_ddot * math.cos(theta) / denom_m
    return x_ddot, theta_ddot


def predict_step(state, force):
    x, x_dot, theta, theta_dot = state
    x_ddot, theta_ddot = _accel((x, x_dot, theta, theta_dot), float(force))
    nx = x + DT * x_dot
    nx_dot = x_dot + DT * x_ddot
    ntheta = _wrap_to_pi(theta + DT * theta_dot)
    ntheta_dot = theta_dot + DT * theta_ddot
    return (nx, nx_dot, ntheta, ntheta_dot)


def rollout(state, forces):
    states = [tuple(state)]
    s = tuple(state)
    for f in forces:
        s = predict_step(s, f)
        states.append(s)
    return states