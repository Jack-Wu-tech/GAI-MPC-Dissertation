"""Rebuild Table 6.2, the force data for Figure 6.1 and the historical timing pool."""

import csv
import hashlib
import itertools
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def checked_file(path, expected):
    p = ROOT / path
    if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch in {path}")
    return p


def checked_asset(asset):
    return checked_file(asset["file"], asset["sha256"])


def csv_rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def table_62():
    index = read_json(ROOT / "holdout/index.json")
    groups = ["G1", "G2", "G3", "G4"]
    states = {f"s{i}_{sign}" for i in (1, 2, 3) for sign in ("pos", "neg")}
    for config in index["configuration"].values():
        checked_asset(config)
    require(set(index["candidates"]) == set(groups), "Incomplete frozen groups")
    require(set(index["states"]) == states, "Incomplete registered starts")
    tasks = {s: read_json(checked_asset(c)) for s, c in index["states"].items()}
    for group in groups:
        for key in ("model", "controller", "design"):
            checked_asset(index["candidates"][group][key])

    results = {}
    hashes = set()
    for run in index["executions"]:
        group, state = run["group"], run["state"]
        key = group, state
        require(key not in results, f"Duplicate group and state {key}")
        task = tasks[state]
        frozen = index["candidates"][group]
        for role in ("model", "controller"):
            require(run["loaded_candidate"][role + "_sha256"] == frozen[role]["sha256"],
                    f"Frozen {role} does not match the run record for {key}")
        trajectory = run["trajectory.csv"]
        require(trajectory["sha256"] not in hashes, f"Repeated trajectory for {key}")
        hashes.add(trajectory["sha256"])
        rows = csv_rows(checked_asset(trajectory))
        judge = read_json(checked_asset(run["judge.json"]))
        require(run["run_id"] == judge["run_id"], f"Incorrect judge for {key}")
        require(len(rows) == task["horizon_steps"], f"Wrong step count for {key}")
        x = abs(float(rows[-1]["x"]) - task["target"]["x"])
        theta = abs(float(rows[-1]["theta"]) - task["target"]["theta"])
        peak = max(abs(float(r["force_requested"])) for r in rows)
        for measured, field in ((x, "cart_final_error"), (theta, "angle_final_error"),
                                (peak, "max_force_abs")):
            require(math.isclose(measured, judge[field], abs_tol=1e-12, rel_tol=0),
                    f"Trajectory and judge disagree on {field} for {key}")
        require((run["A"], run["B"]) == (judge["A"], judge["B"]), f"Verdict mismatch for {key}")
        joint = judge["A"] == judge["B"] == "pass"
        require(joint == run["joint"], f"Joint verdict mismatch for {key}")
        results[key] = x, theta, peak, joint
    require(set(results) == set(itertools.product(groups, states)), "Incomplete execution grid")
    print("Table 6.2. Six registered starts per controller")
    print("group  A&B  worst terminal |x| (m)  worst terminal |theta| (rad)  peak request (N)")
    for group in groups:
        x, theta, peak, passed = zip(*(results[group, s] for s in states))
        print(f"{group}     {sum(passed)}/6  {max(x):20.6f}  {max(theta):28.6f}  {max(peak):16.3f}")
    print("\nFigure 6.1. Maximum requested force over the two signs at each absolute angle (N)")
    print("group    0.06 rad    0.10 rad    0.14 rad")
    for group in groups:
        force = [max(results[group, f"s{i}_{sign}"][2] for sign in ("pos", "neg"))
                 for i in (1, 2, 3)]
        print(f"{group}       " + "       ".join(f"{v:.3f}" for v in force))


def percentile(values, p):
    sorted_values = sorted(values)
    h = (len(values) - 1) * p
    lo, hi = math.floor(h), math.ceil(h)
    return sorted_values[lo] + (h - lo) * (sorted_values[hi] - sorted_values[lo])


def historical_timing():
    index = read_json(ROOT / "historical/timing/index.json")
    categories = {"public_8": 8, "holdout_24": 24, "paired_revisions_3": 3}
    expected = {**categories, "paired_baselines_2": 2, "pack_reference_3": 3}
    counts = dict.fromkeys(expected, 0)
    grouped = {key: [] for key in expected}
    seen = set()
    values = []
    for row in index["rows"]:
        included = row["category"] in categories
        require(included == row["included"], "Timing eligibility mismatch")
        digest = row["source_sha256"]
        rows = csv_rows(checked_file(row["file"], digest))
        times = [float(r[row["column"]]) for r in rows]
        require(all(math.isfinite(t) and t >= 0 for t in times), "Invalid timing")
        require(len(times) == row["steps"], f"Timing row count mismatch for {row['file']}")
        counts[row["category"]] += 1
        grouped[row["category"]].extend(times)
        if included:
            require(digest not in seen, "Repeated CSV in timing pool")
            seen.add(digest)
            values.extend(times)
    require(counts == expected and len(values) == 8750, "Wrong timing pool")
    print("\nTable C.4 and standalone pack readings (ms)")
    print("set                   runs  steps    median       P95   maximum")
    for key, times in grouped.items():
        print(f"{key:21s} {counts[key]:4d} {len(times):6d} "
              f"{percentile(times, .5):9.4f} {percentile(times, .95):9.4f} {max(times):9.4f}")
    over_20 = sum(t > 20 for t in values)
    median, p95 = percentile(values, 0.5), percentile(values, 0.95)
    for value, key in [(median, "median"), (p95, "p95"), (max(values), "max"), (over_20, "over")]:
        require(math.isclose(value, index["original_aggregate"][key], abs_tol=1e-10, rel_tol=0),
                f"Historical timing aggregate differs for {key}")
    print(f"\nHistorical controller.step(): {len(seen)} runs, {len(values)} steps, "
          f"median {median:.4f} ms, P95 {p95:.4f} ms, max {max(values):.4f} ms, >20 ms {over_20}")


if __name__ == "__main__":
    table_62()
    historical_timing()
