# Reproducing the dissertation

The reference document is the author's 93-page Reviewed (2) PDF. The original electronic supplement and its expected stdout are retained inside [the archived ZIP](supplement/MPC_Companion_v3.zip). The [evidence index](EVIDENCE_INDEX.md) identifies which files underpin each table. The levels below describe reproduction activities. L1, L2 and L3 in Chapter 4 describe information and revision conditions.

## 1. Recalculate from archived results

Use a clean checkout and a writable output directory outside it. On the Windows verification host, Python 3.10.20 had NumPy 2.2.6, SciPy 1.15.3 and Matplotlib 3.10.8 installed. The command in the [README](README.md) checks every inventoried repository file before running. It saves figure PNGs, per-study outputs, display tables and a receipt with output digests. Each invocation requires a new output directory.

| Output | What to compare |
|---|---|
| `v3_tables.txt` | The original supplement's default printed output is compared byte for byte with its expected file. The detailed mode adds the 36 case records and the four paired sign-intervention cases. |
| `cartpole.txt` | Use the production judges, recorded trajectories and generation ledger to count stopping candidates, intermediate results, delivered feedback and model costs. The original physical task is A. Old B v1 scores the declared method and recognized evidence. It cannot establish per-step identity of the first solver action. |
| `transfer.txt` | Compare the two registered targets and two information conditions, including the unsuccessful slot. Match the saved first plan element to the request and the applied action for each completed step. Failed solver attempts contribute no applied action. |
| `holdout.txt` | Compute the worst errors and request peaks per frozen controller over six starts. Reused historical run IDs require the controller, initial condition and trajectory hash for disambiguation. |
| `figures/` | Regenerate the two diagrams and four data figures using the published v3 rendering script and its embedded plotting inputs. The archived experiment summaries and profiles can be inspected separately. Fonts, rendering library versions and platform affect pixel identity. |

In formal cart-pole, the cost unit is a unique request, including three historical T1 requests used in the continuation. Count a shared L2 parent once when adding across the study. Generation seconds are request wall time. Per-step controller time is bounded by the call to `controller.step()` and should be read from the original CSV. The historical 8,750-step timing audit covers different controllers. The formal timing sample comprises 7,000 completed calls.

## 2. Replay a frozen program

`--replay-cartpole` runs the frozen T2-L2 controller for e1. A portable implementation of the registered plant advances its own state from the initial condition using the controller request and the actuator limit. At all 250 steps it compares the signed four-state vector, request and applied force against the original trajectory, with absolute tolerance 1e-8 in each column's units. It verifies the controller digest before loading it. This is an archival replay with a separate plant implementation. Original judge records remain the source for A/B.

The transfer verification reruns 48 primary feasible-set decisions and 12 secondary parameter probes. With `--replay-transfer` it also compares the full force plans, both states, requests and applied forces for the 120-step P01/E1 profile. The offline acceptance recorded Python 3.10.20, NumPy 2.2.6 and SciPy 1.15.3. Per-worker records confirm the formal Python version and platform but omit the individual library versions. The closed-loop quadratic program used SLSQP with `ftol=1e-10` and at most 300 iterations. Both directions of feasible-set containment use HiGHS LPs with primal and dual feasibility tolerances of 1e-9. The set acceptance tolerance is 1e-6 N. [The transfer archive](transfer/README.md) describes its solver inputs, frozen functions, tests and unsuccessful attempts.

The T2 sign intervention recorded Windows build 26200 and Python 3.12.14, a single case at a time, and only the controller call inside the timer. Original CPU load and frequency were unrecorded. A numerical replay therefore checks dynamics and actions. The reported controller and generation times come from the archived runs.

## 3. Independently repeat a generation study

The task statements, model configuration, available request text, trial assignments, development feedback and stopping rules describe the historical procedures. The formal cart-pole study used the service name `deepseek-flash`, disabled thinking and a 16,384-token output cap. For constraint transfer, consult the registered system and user material and the actual request bodies under [transfer](transfer/README.md). A fresh generation would be a separate study with its own approvals, environment and accounting. An immutable supplier model revision and historical server state are unknown.

## Where the archive places a limit

- Rights to redistribute third-party retrieval passages in the formal cart-pole requests were unconfirmed. The portable request records identify omissions and source digests. An authorized holder of the originals can check the exact bytes. A reader using the portable copy alone cannot reconstruct those complete prompts.
- The Reviewed (2) supplement recorded a limitation on the availability of the 1,921 transfer action records. This repository adds a later recovery from the formal freeze. The verify command now checks both action differences from the archived plans and trajectories.
- Eight prematurely started evaluations from the earlier cart-pole batch are segregated from the recovered formal results. The earlier evaluator shared a process with its coordinator. Chapter 4's formal results use the independent final evaluation after freezing.
- The historical reference task and judge fingerprints could be matched. The runner fingerprint differs, and the reference comparison retains its original qualification. Third-party simulation assets and private host launch/account records are subject to the scope described in the component indexes.
- The original plots use the supplement author's printed/sample-index conventions. Rendering them tests preservation of the published figures. Trace-level recomputations and their time conventions are documented with the respective study.
