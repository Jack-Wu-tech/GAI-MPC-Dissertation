"""Rebuild the formal cart-pole tables using archived bytes, without executing candidates."""

import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "cartpole"
FILES = ("model_candidate.py", "controller_candidate.py", "design.json", "receipt.json")
LAYERS = ("L1", "L2", "L3")
CASES = ("e1", "e2", "e3", "e4")


def read_json(path):
    return json.loads(path.read_bytes())


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def same(actual, expected, name):
    if isinstance(expected, float):
        check(math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-10),
              f"{name}: {actual} != {expected}")
    else:
        check(actual == expected, f"{name}: {actual} != {expected}")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_manifest(folder, expected):
    digest = hashlib.sha256()
    for name in FILES:
        data = (folder / name).read_bytes()
        file_digest = hashlib.sha256(data)
        same(file_digest.hexdigest(), expected[name], str(folder / name))
        for part in (name.encode(), str(len(data)).encode(), file_digest.digest()):
            digest.update(part + b"\x00")
    return digest.hexdigest()


def generation_table():
    totals = {k: Counter() for k in LAYERS}
    diagnostic_count = 0
    generations = read_json(ROOT / "generation_index.json")
    ids = {g["label"]: g["submission_id"] for g in generations}
    same(len(set(ids.values())), 12, "unique submissions")
    same(len({g["generation_id"] for g in generations}), 12, "unique generations")
    for g in generations:
        label, layer = g["label"], g["layer"]
        candidate = ROOT / "candidates" / label
        same(frozen_manifest(candidate, g["candidate_files"]), g["submission_sha256"], label)
        folder = ROOT / "generation" / label
        for name, field in (("response.sse", "response_sse_sha256"),
                            ("accepted.txt", "accepted_text_sha256")):
            same(sha(folder / name), g[field], str(folder / name))
        request_file = ROOT / g["request_file"]
        same(sha(request_file), g["request_staged_sha256"], label + " request")
        events = [json.loads(line[6:]) for line in (folder / "response.sse").read_text("utf-8").splitlines()
                  if line.startswith("data: {")]
        start = events[0]["message"]
        same(start["id"], g["provider_message_id"], label + " stream ID")
        same(events[-1]["type"], "message_stop", label + " complete stream")
        parts = [e["delta"]["text"] for e in events if e["type"] == "content_block_delta"]
        same("".join(parts).encode("utf-8") == (folder / "accepted.txt").read_bytes(),
             True, label + " decoded bytes")
        terminal = next(e for e in events if e["type"] == "message_delta")
        same(terminal["usage"], g["usage"], label + " ledger usage")
        tokens = sum(terminal["usage"][f] for f in ("input_tokens", "cache_read_input_tokens",
                     "cache_creation_input_tokens", "output_tokens"))
        cost = totals[layer]
        cost.update(requests=1, tokens=tokens, ms=g["request_wall_ms"])
        request = read_json(request_file)
        same(request["model"], "deepseek-flash", label + " model")
        if layer == "L3":
            text = request["messages"][0]["content"][0]["text"]
            boundary = "Development evaluation observations from the host for this frozen parent:"
            payload = json.JSONDecoder().raw_decode(text.rsplit(boundary, 1)[1].lstrip())[0]
            dev = folder / "parent_dev_judge.json"
            same(sha(dev), g["parent_dev_judge_sha256"], label + " development judge")
            observed = read_json(dev)
            same((payload["A"], payload["B"]), (observed["A"], observed["B"]), label + " feedback verdicts")
            diagnostic = bool(payload.get("candidate_runtime_failure") or payload.get("declared_reasons"))
            diagnostic_count += int(diagnostic)
            cost.update(feedback=1)
            parent = label[:2] + ("-L2" if g["revision"] == 1 else "-L3-r1")
            same(g["parent_submission_ids"], [ids[parent]], label + " parent")
            print(label, "delivered feedback", json.dumps(payload, sort_keys=True))
    same(diagnostic_count, 2, "feedback containing a specific diagnostic")
    expected = [(3, 0, 17878, 66.84), (3, 0, 21327, 62.29), (6, 6, 83080, 151.13)]
    for layer, target in zip(LAYERS, expected):
        data = totals[layer]
        cost = (data["requests"], data["feedback"], data["tokens"], round(data["ms"] / 1000, 2))
        same(cost, target, layer + " requests/feedback/tokens/wall seconds")
        print(layer, "requests/feedback/tokens/s", *cost)
    for name, layers, expected in [("unique", LAYERS, (12, 122285, 280.25)),
                                   ("L3 including L2", ("L2", "L3"), (9, 104407, 213.42))]:
        total = sum((totals[k] for k in layers), Counter())
        same((total["requests"], total["tokens"], round(total["ms"] / 1000, 2)), expected, name)
        print(name, "requests/tokens/s", *expected)
    return ids


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def evaluate(case, ids):
    label, key, role = case["label"], case["case"], case["role"]
    folder = ROOT / "runs" / role / label / key
    for name, field in [("run.portable.json", "portable_run_sha256"), ("judge.json", "judge_sha256"),
                        ("trajectory.csv", "trajectory_sha256")]:
        same(sha(folder / name), case[field], str(folder / name))
    run, judge = (read_json(folder / name) for name in ("run.portable.json", "judge.json"))
    for field in ("submission_id", "run_id"):
        same(judge[field], case[field], f"{label}/{key} judge {field}")
        same(run[field], case[field], f"{label}/{key} run {field}")
    if role != "researcher_sign_change":
        same(ids[label], case["submission_id"], label + " candidate")
    for module in ("model", "controller"):
        path = ROOT / "candidates" / label / (module + "_candidate.py")
        same(sha(path), run["candidate"][module + "_sha256"], str(path))
    task = ROOT / "tasks" / (key + ".json")
    same(sha(task), run["task_sha256"], str(task))
    same(sha(ROOT / "evaluation/protocol_v1.py"), run["validator_sha256"], label + " B source")
    same(run["trajectory"]["sha256"], case["trajectory_sha256"], label + " run/CSV")
    config = read_json(task)
    target, criteria, n = config["target"], config["success_criteria"], config["horizon_steps"]
    trace = read_csv(folder / "trajectory.csv")
    recorded_a = run["acceptance"]["A_control_task"]
    metrics, method = recorded_a["metrics"], run["acceptance"]["B_mpc_implementation"]
    same(len(trace), metrics["steps"], str(folder))
    same(len(trace), run["trajectory"]["steps"], label + " completed steps")
    failure = run.get("candidate_runtime_failure")
    result = dict(full=len(trace) == n, upright=False, joint=False, timings=[], rows=trace)
    if failure:
        expected_step = None if failure["phase"] == "controller_import" else 0
        same((len(trace), failure["step"]), (0, expected_step), label + " pre-action stop")
        a, b = "fail", "not_evaluated"
    else:
        same(len(trace), n, label + " full trajectory")
        last = trace[-1]
        angles = [abs(wrap(float(row["theta"]) - target["theta"])) for row in trace]
        positions = [abs(float(row["x"]) - target["x"]) for row in trace]
        dx, dw = float(last["x_dot"]), float(last["theta_dot"])
        upright = (angles[-1] <= criteria["angle_final_error_max"] and
                   abs(dw) <= criteria["theta_dot_final_abs_max"])
        cart = positions[-1] <= criteria["cart_final_error_max"] and abs(dx) <= criteria["x_dot_final_abs_max"]
        stable = max(angles) <= criteria["divergence_angle_abs_max"]
        window = max(1, int(n * criteria["settle_window_fraction"]))
        outside = sum(positions[i] > criteria["cart_final_error_max"] or angles[i] > criteria["angle_final_error_max"]
                      or abs(float(trace[i]["theta_dot"])) > criteria["theta_dot_final_abs_max"]
                      or abs(float(trace[i]["x_dot"])) > criteria["x_dot_final_abs_max"] for i in range(-window, 0))
        raw = [abs(float(row["force_requested"])) for row in trace]
        raw_oor = sum(force > 10 + 1e-9 for force in raw)
        solver_errors = sum(any(word in row["status"].lower() for word in ("failed", "error")) for row in trace)
        for field, value in [("angle_final_error", angles[-1]), ("cart_final_error", positions[-1]),
                             ("max_angle_abs", max(angles)), ("upright_success", upright),
                             ("cart_position_success", cart), ("simulation_stable", stable), ("settled", outside == 0)]:
            same(value, metrics[field], label + "/" + key + " " + field)
        same(raw_oor, recorded_a["raw_out_of_bound_count"], label + " raw force")
        same(solver_errors, recorded_a["solve_fail_count"], label + " solver status")
        okay = stable and upright and cart and (not criteria["require_settled"] or outside == 0)
        bounded = all(abs(float(row["force_applied"])) <= 10 + 1e-9 for row in trace)
        a = "pass" if okay and bounded and not raw_oor and not solver_errors else "fail"
        evidence = method["trace_evidence"]
        same(evidence["ok"], bool(evidence["online_steps"] or evidence["offline_steps"]), label + " evidence")
        b = "pass" if method["declared_ok"] and evidence["ok"] and not method["protocol_errors"] else "fail"
        timings = [float(row["solve_ms"]) for row in trace]
        result.update(upright=upright, joint=(a == b == "pass"), timings=timings, terminal_cart_abs_error_m=positions[-1],
                      terminal_angle_abs_error_rad=angles[-1], terminal_x_dot_m_s=dx, terminal_theta_dot_rad_s=dw,
                      peak_abs_theta_rad=max(angles), peak_abs_requested_force_N=max(raw),
                      samples_above_1_2_rad=sum(x > 1.2 for x in angles), tail_outside_criteria_samples_of_50=outside,
                      step_median_ms=statistics.median(timings), step_p95_nearest_rank_ms=sorted(timings)[math.ceil(.95*n)-1])
    same((a, b), (judge["A"], judge["B"]), label + "/" + key + " original judge")
    same((a, b), (recorded_a["verdict"], method["verdict"]), label + "/" + key + " original run")
    result.update(A=a, B_v1=b, steps=len(trace))
    return result


def sign_intervention(results):
    folder = ROOT / "candidates/T2-L2-sign-only"
    proof = read_json(folder / "provenance.json")
    parent = ROOT / "candidates" / proof["parent_label"]
    same(frozen_manifest(parent, proof["parent_files"]), proof["parent_submission_sha256"], "baseline manifest")
    same(frozen_manifest(folder, proof["derived_files"]), proof["derived_submission_sha256"], "derived manifest")
    for name in FILES:
        raw = (parent / name).read_bytes()
        if name == "controller_candidate.py":
            same(raw.count(b"th_u = k_u"), 1, "single force coefficient")
            raw = raw.replace(b"th_u = k_u", b"th_u = -k_u")
        check(raw == (folder / name).read_bytes(), "unexpected intervention change in " + name)
    records = read_csv(folder / "recorded_comparison.csv")
    same(len({(r["case"], r["version"]) for r in records}), 8, "four sign-intervention pairs")
    for row in records:
        prefix = ("formal", "T2-L2") if row["version"] == "parent" else ("researcher_sign_change", "T2-L2-sign-only")
        result = results[(*prefix, row["case"])]
        for key in row.keys() - {"case", "version", "theta0_rad"}:
            expected = row[key] if key in ("A", "B_v1") else float(row[key])
            same(result[key], expected, "sign intervention " + key)
    keys = ("steps", "A", "B_v1", "terminal_cart_abs_error_m", "terminal_angle_abs_error_rad", "terminal_x_dot_m_s",
            "terminal_theta_dot_rad_s", "peak_abs_theta_rad", "peak_abs_requested_force_N", "step_median_ms",
            "step_p95_nearest_rank_ms")
    print("T2-L2 parent -> sign intervention, " + ", ".join(keys))
    for key in CASES:
        pair = [results[("formal", "T2-L2", key)], results[("researcher_sign_change", "T2-L2-sign-only", key)]]
        print(key, *[f"{pair[0][field]} -> {pair[1][field]}" for field in keys], sep=" | ")


def t3_revision(results):
    for role, label, expected in [
        ("formal", "T3-L2", ([0.96], 1.607, 1.587)),
        ("intermediate_r1", "T3-L3-r1", ([1.12, 1.52], 0.358, -0.115)),
    ]:
        rows = results[(role, label, "e1")]["rows"]
        inside = [abs(float(r["x"])) <= 0.35 for r in rows]
        same(inside[0], True, label + " starting in tolerance")
        crossings = [float(rows[i]["t"]) for i in range(1, len(rows)) if inside[i] != inside[i-1]]
        peak = max(abs(float(r["x"])) for r in rows)
        end = float(rows[-1]["x"])
        same((crossings, round(peak, 3), round(end, 3)), expected, label + " e1 position history")
        print(label, "e1 archived crossing labels (s), peak |x|, signed final x (m):", crossings, peak, end)


def main():
    ids = generation_table()
    results = {}
    cases = read_json(ROOT / "case_index.json")
    for case in cases:
        key = (case["role"], case["label"], case["case"])
        check(key not in results, "duplicate case " + str(key))
        results[key] = evaluate(case, ids)
    same(len(results), 52, "distinct evaluated cases")
    timing = []
    formal_b = Counter()
    for layer, target in zip(LAYERS, [(2, 2, 0), (3, 2, 0), (2, 2, 0)]):
        folded = Counter()
        for block in ("T1", "T2", "T3"):
            label = block + "-" + (layer if layer != "L3" else "L3-r2")
            rows = [results[("formal", label, e)] for e in CASES]
            for field in ("full", "upright", "joint"):
                folded[field] += all(row[field] for row in rows)
            for row in rows:
                timing.extend(row["timings"])
                formal_b[row["B_v1"]] += 1
                same(row["A"], "fail", label + " formal A")
        actual = tuple(folded[k] for k in ("full", "upright", "joint"))
        same(actual, target, layer + " formal four-state candidates")
        print(layer, "four-state complete/upright/joint (out of 3)", *actual)
    same(formal_b, {"fail": 28, "not_evaluated": 8}, "36 final B decisions")
    same((len(timing), sum(t > 20 for t in timing)), (7000, 4140), "formal timing observations")
    print("formal B:", dict(formal_b), "pooled controller calls/over 20 ms:", len(timing), sum(t > 20 for t in timing))
    supplement = [v for (role, _, _), v in results.items() if role == "intermediate_r1"]
    same((len(supplement), sum(v["full"] for v in supplement), sum(v["A"] == "pass" for v in supplement)),
         (12, 8, 3), "intermediate revision evaluations")
    t3_revision(results)
    sign_intervention(results)
    print("Verified 12 generations and 52 distinctly labelled case records.")


if __name__ == "__main__":
    main()
