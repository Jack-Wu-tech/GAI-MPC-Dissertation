"""Representative replay of the unchanged T2-L2 executable, with a portable Euler plant."""
import csv
import hashlib
import json
import math
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
CONTROLLER_SHA = "ea55ab57ad3c7744b3989e1bd6dfd1ebf531663b97ed96fcded5ac1bc038e2ab"
STATE = ("x", "x_dot", "theta", "theta_dot")


def advance(state, force, dt, plant):
    x, v, theta, omega = state
    mass = plant["cart_mass"] + plant["pole_mass"]
    ml = plant["pole_mass"] * plant["pole_length"]
    c, s = math.cos(theta), math.sin(theta)
    z = (force + ml * omega * omega * s - plant["friction"] * v) / mass
    denominator = plant["pole_length"] * (4 / 3 - plant["pole_mass"] * c * c / mass)
    angular_acceleration = (plant["gravity"] * s - c * z) / denominator
    acceleration = z - ml * angular_acceleration * c / mass
    angle = theta + dt * omega
    while angle > math.pi:
        angle -= 2 * math.pi
    while angle < -math.pi:
        angle += 2 * math.pi
    return x + dt * v, v + dt * acceleration, angle, omega + dt * angular_acceleration


def main():
    task = json.loads((ROOT / "cartpole/tasks/e1.json").read_bytes())
    path = ROOT / "cartpole/candidates/T2-L2/controller_candidate.py"
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != CONTROLLER_SHA:
        raise ValueError("Unexpected T2-L2 controller bytes")
    candidate = ModuleType("t2_l2")
    exec(compile(source, path.name, "exec"), candidate.__dict__)
    state = tuple(task["start"][key] for key in STATE)
    differences = {key: 0.0 for key in (*STATE, "force_requested", "force_applied")}
    with (ROOT / "cartpole/runs/formal/T2-L2/e1/trajectory.csv").open(encoding="utf-8-sig", newline="") as stream:
        archived = list(csv.DictReader(stream))
    if len(archived) != task["horizon_steps"]:
        raise ValueError("Unexpected trajectory length")
    for step, recorded in enumerate(archived):
        context = {"step": step, "dt": task["dt"], "limits": {"force_abs_max": 10.0},
                   "goal_x": task["target"]["x"], "goal_theta": task["target"]["theta"]}
        request = float(candidate.step(state, context)["action"])
        applied = min(max(request, -10.0), 10.0)
        state = advance(state, applied, task["dt"], task["plant"])
        replayed = dict(zip(STATE, state), force_requested=request, force_applied=applied)
        for key, value in replayed.items():
            difference = abs(value - float(recorded[key]))
            if not math.isfinite(difference):
                raise ValueError(f"Non-finite difference at step {step} for {key}")
            differences[key] = max(differences[key], difference)
    print(json.dumps({"case": "T2-L2/e1", "steps": len(archived),
                      "max_absolute_difference_by_column": differences, "tolerance": 1e-8}, indent=2))
    if any(error > 1e-8 for error in differences.values()):
        raise ValueError("Representative replay differs from the archived trajectory")


if __name__ == "__main__":
    main()
