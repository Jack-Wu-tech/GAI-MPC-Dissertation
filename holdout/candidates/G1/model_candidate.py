"""Model candidate for the single cart-pole inverted pendulum.

Contract v2 reference
---------------------
State  s = (x, x_dot, theta, theta_dot)
Input  u = (force) [N]
theta = 0 is upright; positive theta tilts the pole toward +x.

The continuous equations below are the standard point-mass cart-pole model
evaluated with the public plant parameters of contract_public_v2.json:

    M = cart_mass = 1.0 kg
    m = pole_mass = 0.1 kg
    l = pole_length = 0.5 m   (distance pivot -> pole centre of mass)
    g = gravity = 9.81 m/s^2
    b = friction = 0.02 N/(m/s)   (viscous damping on the cart)

    denom      = M + m - m*cos(theta)^2
    x_ddot     = (F - b*x_dot + m*l*theta_dot^2*sin(theta)
                  - m*g*sin(theta)*cos(theta)) / denom
    theta_ddot = (g*sin(theta) - x_ddot*cos(theta)) / l

The continuous model is discretised with a classical RK4 step of dt = 0.02 s,
which is the step used by the benchmark environment.
"""

import math

MODEL_ID = "cartpole_pointmass_rk4_v2"

DT = 0.02

PARAMS = {
    "cart_mass": 1.0,
    "pole_mass": 0.1,
    "pole_length": 0.5,
    "gravity": 9.81,
    "friction": 0.02,
}

STATE_ORDER = ["x", "x_dot", "theta", "theta_dot"]
STATE_UNITS = ["m", "m/s", "rad", "rad/s"]
INPUT_UNITS = ["N"]

MODEL_META = {
    "model_id": MODEL_ID,
    "variant": "single_cart_pole",
    "state_order": STATE_ORDER,
    "state_units": STATE_UNITS,
    "input": ["force"],
    "input_units": INPUT_UNITS,
    "parameters": dict(PARAMS),
    "equations": [
        "denom = M + m - m*cos(theta)^2",
        "x_ddot = (F - b*x_dot + m*l*theta_dot^2*sin(theta) - m*g*sin(theta)*cos(theta)) / denom",
        "theta_ddot = (g*sin(theta) - x_ddot*cos(theta)) / l",
        "x_dot_next = x_dot + dt*x_ddot ; theta_dot_next = theta_dot + dt*theta_ddot",
    ],
    "units": {
        "x": "m", "x_dot": "m/s", "theta": "rad", "theta_dot": "rad/s",
        "force": "N", "dt": "s",
    },
    "discretization": "classical RK4, fixed step dt = 0.02 s",
    "sign_convention": "theta = 0 upright; theta > 0 tilts the pole toward +x; positive force pushes the cart toward +x.",
    "assumptions": [
        "point-mass pole at distance l from the pivot (lumped inertia m*l^2)",
        "viscous cart friction proportional to x_dot",
        "no rail limit, no actuator delay, ideal force source",
    ],
    "state_derivative_definition": "state_dot = (x_dot, x_ddot, theta_dot, theta_ddot)",
}

# ---------------------------------------------------------------------------
# dynamics
# ---------------------------------------------------------------------------

def derivs(state, force, params=None):
    """Continuous-time derivative of the 4-state cart-pole model."""
    if params is None:
        params = PARAMS
    x, x_dot, theta, theta_dot = (float(state[0]), float(state[1]),
                                  float(state[2]), float(state[3]))
    M = float(params["cart_mass"])
    m = float(params["pole_mass"])
    l = float(params["pole_length"])
    g = float(params["gravity"])
    b = float(params["friction"])

    s = math.sin(theta)
    c = math.cos(theta)
    w = theta_dot
    denom = M + m - m * c * c
    if abs(denom) < 1e-9:
        denom = 1e-9
    x_ddot = (float(force) - b * x_dot + m * l * w * w * s - m * g * s * c) / denom
    theta_ddot = (g * s - x_ddot * c) / l
    return (x_dot, x_ddot, w, theta_ddot)


def _rk4(state, force, dt, params=None):
    x = [float(state[0]), float(state[1]), float(state[2]), float(state[3])]
    k1 = derivs(x, force, params)
    x2 = [x[i] + 0.5 * dt * k1[i] for i in range(4)]
    k2 = derivs(x2, force, params)
    x3 = [x[i] + 0.5 * dt * k2[i] for i in range(4)]
    k3 = derivs(x3, force, params)
    x4 = [x[i] + dt * k3[i] for i in range(4)]
    k4 = derivs(x4, force, params)
    return [x[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
            for i in range(4)]


def predict_step(state, force, dt=None, params=None):
    """One-step prediction: s_{k+1} = f_dt(s_k, force_k).

    Returns a list of four floats in the contract state order.
    """
    if dt is None:
        dt = DT
    return _rk4(state, force, float(dt), params)


def rollout(state, forces, dt=None, params=None):
    """Open-loop rollout.

    Returns the full trajectory as a list of length len(forces)+1:
    [s_0, s_1, ..., s_N], where s_0 = list(state).
    """
    if dt is None:
        dt = DT
    x = [float(state[0]), float(state[1]), float(state[2]), float(state[3])]
    traj = [list(x)]
    for u in forces:
        x = _rk4(x, u, float(dt), params)
        traj.append(list(x))
    return traj


# Convenience aliases used by some harnesses.
def model_step(state, force, ctx=None):
    return predict_step(state, force, DT)


def model_rollout(state, forces, ctx=None):
    return rollout(state, forces, DT)
