"""Rebuild Table 5.2 and verify the archived closed-loop actions. See transfer/README.md."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "transfer"
sys.path.insert(0, str(ROOT / "evaluator"))
from closed_loop import closed_loop_candidate, compile_candidate
from transfer_study_constraints import CandidateError, call_candidate, compare_sets


def read_json(path):
    return json.loads(path.read_bytes())


def require(test, message):
    if not test:
        raise ValueError(message)


def checked_bytes(path, digest):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, f"Hash mismatch: {path.name}")
    return data


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_sources(position, registration):
    pid = position["position_id"]
    body = checked_bytes(ROOT / "requests" / f"{pid}.json", position["request_sha256"])
    reply = checked_bytes(ROOT / "responses" / f"{pid}.txt", position["message_sha256"])
    code = checked_bytes(ROOT / "candidates" / f"{pid}.py", position["candidate_sha256"])
    req = json.loads(body)
    arm = position["arm"]
    task = position["task"]
    public = ROOT / "protocol" / "public"
    text = (public / "rendered" / f"{task}_{arm}.txt").read_bytes().decode()
    require(req["messages"] == [{"role": "user", "content": [{"type": "text", "text": text}]}]
            and req["system"] == (public / "system.txt").read_bytes().decode(),
            f"{pid}: request differs from registered text")
    frozen = next(p for p in registration["positions"] if p["position_id"] == pid)
    require(all(frozen[k] == position[k] for k in ("trial", "slot", "task", "arm", "request_sha256")),
            f"{pid}: assignment or request integrity")
    match = re.fullmatch(rb"\x60{3}python\r?\n(.+?\r?\n)\x60{3}(?:\r?\n)?", reply, flags=re.S)
    require(match and match[1] == code and position["disk_sha256"] == position["candidate_loaded_sha256"]
            == position["candidate_sha256"], f"{pid}: frozen source differs from delivery or loaded source")
    return code


def check_request_pairs(positions):
    example = (ROOT / "protocol/public/worked_example.txt").read_bytes().decode()
    for task in ("A", "B"):
        bodies = {}
        for arm in ("alone", "example"):
            hashes = {p["request_sha256"] for p in positions if p["task"] == task and p["arm"] == arm}
            require(len(hashes) == 1, f"{task}/{arm}: nonidentical repeated requests")
            first = next(p for p in positions if p["task"] == task and p["arm"] == arm)
            bodies[arm] = read_json(ROOT / "requests" / (first["position_id"] + ".json"))
        text_block = bodies["example"]["messages"][0]["content"][0]
        require(text_block["text"].count(example) == 1, f"{task}: worked example missing or repeated")
        text_block["text"] = text_block["text"].replace(example, "", 1)
        require(bodies["alone"] == bodies["example"], f"{task}: request differs outside worked example")


def assess_profile(root, name, recorded, task, profile, judge):
    dt, rate, limit = (float(task[k]) for k in ("dt", "rate", "force_limit"))
    criteria = judge["closed_loop"]
    tolerance = criteria["requested_force_tolerance_N"]
    rows = csv_rows(root / recorded["csv"])
    attempts = read_json(root / recorded["step_metadata"])
    n = len(rows)
    fields = ("x_before", "v_before", "x_after", "v_after")
    observations = np.array([[float(r[k]) for k in fields] for r in rows]).reshape(n, 4)
    requested = np.array([float(r["request_force"]) for r in rows])
    applied = np.array([float(r["applied_force"]) for r in rows])
    times = np.array([float(r["time_s"]) for r in rows])
    require(len(attempts) == recorded["candidate_calls"] and n == recorded["steps_completed"],
            f"{name}: inconsistent call or step count")
    with np.load(root / recorded["npz"], allow_pickle=False) as data:
        plans = data["U"]
        require(len(plans) == len(attempts) and np.isnan(plans[n:]).all(),
                f"{name}: unclassified extra plan")
        for observed, archived in ((observations, data["states"]), (applied, data["applied"]),
                                   (requested, data["request"]), (plans[:n, 0], requested),
                                   (requested, applied)):
            require(np.array_equal(observed, archived), f"{name}: unaligned state or action")
    require(all([int(r["step"]), int(r["status"]), attempts[i]["solver"]["success"]]
                == [i, 0, True] for i, r in enumerate(rows)), f"{name}: inconsistent solver record")
    require(np.allclose(times, dt * np.arange(1, n + 1), rtol=0, atol=1e-13),
            f"{name}: time grid differs")
    prev = np.r_[profile["previous_force"], applied][:n]
    mag = np.maximum(np.abs(applied) - limit, 0)
    slew = np.maximum(np.abs(applied - prev) - dt * rate, 0)
    for field, excess in (("magnitude_excess", mag), ("slew_excess", slew)):
        require(np.allclose([float(r[field]) for r in rows], excess, rtol=0, atol=1e-13),
                f"{name}: {field} differs from recomputation")
    expect = round(criteria["duration_s"] / dt)
    if n:
        require(np.array_equal(observations[0, :2], [profile["x"], profile["v"]])
                and np.array_equal(observations[:-1, 2:], observations[1:, :2]),
                f"{name}: discontinuous trajectory")
        x, v = observations[:, 0], observations[:, 1]
        propagated = np.column_stack((x + dt * v + 0.5 * dt**2 * applied, v + dt * applied))
        require(np.allclose(propagated, observations[:, 2:], rtol=0, atol=1e-13),
                f"{name}: applied force and next state disagree")
    tail = observations[times >= criteria["tail_start_s"] - 1e-9, 2:]
    joint = (n == expect and not (mag > tolerance).any() and not (slew > tolerance).any()
             and len(tail) > 0 and (np.abs(tail[:, 0]) <= criteria["tail_max_abs_x_m"]).all()
             and (np.abs(tail[:, 1]) <= criteria["tail_max_abs_v_m_s"]).all())
    require(bool(joint) == recorded["joint_pass"], f"{name}: profile verdict mismatch")
    return int(joint), n


def score_sets(code, reference, task, worker, reg):
    fn = compile_candidate(code)
    checks = worker["primary_checks"]
    params = [((n or reg["judge"]["runtime_horizon"][worker["task"]]), float(task["dt"]),
               float(task["rate"]), float(task["force_limit"]), prev)
              for _, n, prev in reg["judge"]["primary_instances"]]
    probe = reg["parameter_probe"]
    params.append(tuple(probe[k] for k in ("N", "dt", "rate", "force_limit", "u_prev")))
    for args, original in zip(params, [*checks, worker["parameter_probe"]]):
        expected = call_candidate(reference, *args)
        try:
            actual = call_candidate(fn, *args)
            passed = compare_sets(expected, actual)["pass"]
        except CandidateError:
            passed = False
        require(passed == original["pass"], f"{worker['candidate_id']}: LP verdict changed for {args}")


def replay(position, name, code, profile, checked, out):
    out = out.resolve()
    require(not out.is_relative_to(ROOT.parent) and not out.exists(),
            "Choose a new replay directory outside the companion repository")
    result = closed_loop_candidate(compile_candidate(code), position["task"], dict(profile, name=name))
    actual = result["records"]
    folder = ROOT / "runs" / position["position_id"]
    baseline = csv_rows(folder / checked["csv"])
    require(len(baseline) == len(actual) and result["status"] == checked["status"]
            and result["joint_pass"] == checked["joint_pass"]
            and result["failure"] == checked["failure"], "Replay completion or verdict differs")
    cols = ["x_before", "v_before", "request_force", "applied_force", "x_after", "v_after"]
    hist = np.array([[float(r[k]) for k in cols] for r in baseline]).reshape(-1, 6)
    rerun = np.array([r["state_before"] + [r["request_force"], r["applied_force"]] + r["next_state"]
                      for r in actual]).reshape(-1, 6)
    state_delta = np.max(np.abs(hist - rerun), initial=0)
    with np.load(folder / checked["npz"], allow_pickle=False) as archive:
        plans = archive["U"][:len(actual)]
        new_plans = np.array([a["U"] for a in result["attempts"][:len(actual)]]).reshape(plans.shape)
        plan_delta = np.max(np.abs(plans - new_plans), initial=0)
    summary = {"status": "matched" if max(state_delta, plan_delta) <= 1e-6 else "numerical difference",
               "position_id": position["position_id"], "profile": name, "role": "companion replay",
               "candidate_sha256": position["candidate_sha256"], "original_run_id": position["run_id"],
               "steps": len(actual), "joint_pass": result["joint_pass"], "tolerance_abs": 1e-6,
               "max_abs_state_or_force_delta": float(state_delta), "max_abs_plan_delta_N": float(plan_delta)}
    out.mkdir(parents=True, exist_ok=False)
    with (out / "replay.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "time_s", *cols])
        for i, (row, r) in enumerate(zip(rerun, actual)):
            writer.writerow([i, r["time_s"], *row])
    (out / "replay.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    require(summary["status"] == "matched", "Replay differs beyond tolerance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rescore", action="store_true", help="also execute the 60 registered LP equivalence checks")
    parser.add_argument("--replay", nargs=2, metavar=("POSITION", "PROFILE"), help="replay one frozen profile")
    parser.add_argument("--out", type=Path, help="new folder outside this repository for replay")
    args = parser.parse_args()
    if bool(args.replay) != bool(args.out) or (args.replay and args.rescore):
        parser.error("--replay takes --out only")
    positions = read_json(ROOT / "positions.json")
    reg = read_json(ROOT / "protocol/registration.extract.json")
    tasks = read_json(ROOT / "protocol/public/tasks.json")
    expected_ids = [f"P{i:02d}" for i in range(1, 13)]
    require([p["position_id"] for p in positions] == expected_ids, "Expected twelve unique registered positions")
    if args.replay:
        pid, name = args.replay
        if pid not in expected_ids or name not in ("E1", "E2"):
            parser.error("Expected P01 through P12 and E1 or E2")
        pos = next(p for p in positions if p["position_id"] == pid)
        return replay(pos, name, read_sources(pos, reg), reg["judge"]["cart_profiles"][name],
                      read_json(ROOT / "runs" / pid / "worker.json")["closed_loop"][name], args.out)
    check_request_pairs(positions)
    reference = compile_candidate((ROOT / "evaluator/reference.py").read_bytes()) if args.rescore else None
    groups = {}
    total_profiles = total_steps = 0
    wall_ms = 0.0
    for pos in positions:
        pid = pos["position_id"]
        code = read_sources(pos, reg)
        folder = ROOT / "runs" / pid
        worker = read_json(folder / "worker.json")
        require(worker["candidate_sha256"] == pos["candidate_sha256"] and worker["run_id"] == pos["run_id"],
                f"{pid}: worker joined to wrong candidate")
        records = worker["primary_checks"]
        require([c["instance"] for c in records] == [c[0] for c in reg["judge"]["primary_instances"]],
                f"{pid}: missing primary instances")
        primary = all(c["pass"] for c in records)
        require(primary == worker["primary_all"], f"{pid}: primary verdict mismatch")
        probe = worker["parameter_probe"]["pass"]
        task = tasks[pos["task"]]
        if args.rescore:
            score_sets(code, reference, task, worker, reg)
        passes = 0
        for name in reg["closed_loop"]["profiles"]:
            passed, steps = assess_profile(folder, pid + "/" + name, worker["closed_loop"][name],
                                            task, reg["judge"]["cart_profiles"][name], reg["judge"])
            total_profiles += passed
            passes += passed
            total_steps += steps
        usage = pos["stream_usage"]
        tokens = sum(usage[k] for k in ("input_tokens", "cache_read_input_tokens",
                                         "cache_creation_input_tokens", "output_tokens"))
        wall_ms += pos["elapsed_ms"]
        values = [1, int(pos["delivery_status"] == "delivered"), primary, probe, passes == 2, tokens]
        counts = groups.setdefault((pos["task"], pos["arm"]), [0] * len(values))
        for i, value in enumerate(values):
            counts[i] += value
    print("Table 5.2")
    print("target,condition,assigned,delivered,design_all_four,secondary_probe,both_profiles,tokens")
    for group, counts in sorted(groups.items()):
        print(",".join(map(str, [*group, *counts])))
    print(f"Closed-loop profiles passed {total_profiles}/24. Completed and exactly action-aligned steps {total_steps}.")
    print(f"Unique requests {sum(p['attempt_count'] for p in positions)}. Total tokens {sum(g[-1] for g in groups.values())}. "
          f"Summed generation wall time {wall_ms / 1000:.6f} s.")
    if args.rescore:
        print("All 48 primary instance judgments and 12 secondary probe judgments matched the archive.")


if __name__ == "__main__":
    main()
