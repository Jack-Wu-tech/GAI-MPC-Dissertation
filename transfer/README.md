# Actuator constraint transfer

Chapter 5 compares two target actuator specifications (A and B). Each of the three blocks included both targets and both input conditions. For each target, one position per block received the problem alone and one received the same problem with a solved example inserted. Each of the twelve registered positions used one generation request. Each delivered a Python function defining the linear constraints on the full planned force sequence.

## Rebuild Table 5.2

From the repository root, using Python with NumPy and SciPy installed:

```console
python -B analysis/transfer.py
python -B analysis/transfer.py --rescore
```

The first command joins each sent request, accepted reply, frozen function, worker judgment and two registered profiles by position, run ID and source hash. It reads the four instance verdicts and separate parameter probe from the worker record, recomputes profile success from the trajectory, and compares the NPZ solver vector's first component, requested force and applied force on each completed step. It checks the sampled dynamics using the recorded applied force. The second command also runs the original bidirectional linear-programming comparison on the 48 design instances and 12 secondary probes using the archived functions.

| Target and input | Assigned | Delivered | All four feasible sets | Parameter probe | Both closed-loop profiles | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A, problem alone | 3 | 3 | 2 | 2 | 2 | 1,891 |
| A, with example | 3 | 3 | 3 | 3 | 3 | 2,479 |
| B, problem alone | 3 | 3 | 3 | 3 | 3 | 1,975 |
| B, with example | 3 | 3 | 3 | 3 | 3 | 2,412 |

Of the 24 candidate/profile combinations, 22 passed. P10 (A, problem alone) completed zero steps on E1 and one on E2 before its function produced a lower bound greater than its upper bound. Its completed E2 step violated the slew limit. Both failure attempts have an empty solver action represented by a NaN plan row in their NPZ. Across all profiles, 1,921 completed steps had identical solver-first, requested and applied force in the archived arrays. The 12 calls consumed 8,757 tokens (4,638 input including cache reads and 4,119 output) and 21.434693 s of summed request wall time. These results belong to the cart actuator transfer study. The dissertation's cart-pole A/B v1 judge is separate.

## Inspect an individual result

- [Positions and costs](positions.json) binds P01 through P12 to schedule, candidate IDs, original worker run IDs, hashes, elapsed milliseconds and returned usage. [Asset inventory](inventory.json) records the research-project relative locators and source digests. Verbatim assets carry their own SHA-256. Derived documents carry the digest of their source. The repository-wide manifest covers distributed files.
- [Registered design](protocol/registration.extract.json) contains scoring instances, profiles, generation settings and assignments. [Actual requests](requests) contain the exact outbound JSON body bytes without transport headers. [Accepted responses](responses) contain the exact received model answer text. The formal streams' SHA-256 digests are retained as `reply_sha256` in the position ledger; raw transport streams contain provider identifiers and remain in the local research archive. `message_sha256` authenticates the distributed answer. [Public input components](protocol/public) and their rendered variants reproduce the input text. Removing the single 608-byte worked example from each example-arm user message restores the corresponding alone-arm message; the surrounding request fields agree.
- [Frozen functions](candidates) use position filenames for browsing. Each file is byte-identical to the fenced answer source, submission freeze and worker-loaded bytes. [Worker outputs](runs) include one LP certificate for each design instance, the secondary probe, and both closed-loop judgments. Each profile has an original CSV, NPZ and step-metadata JSON. The CSV lists the applied force and next state. In the NPZ, `U[k, 0]`, `request[k]` and `applied[k]` refer to the same completed step. The step metadata maps original and normalized constraints to the NPZ arrays and reports solver status. A failed attempt may have no completed state transition.
- [Evaluator](evaluator) contains the original validation/feasible-set code and the registered model, QP and closed-loop numerical functions extracted from the operational module. The latter received standalone imports. [Fixtures](fixtures) preserve offline boundary, counterexample, witness, first-force wiring and pilot results; [registered samples](protocol/private/samples.json) and [pilot materials](protocol/pilot) are also available. Pilot and fixture rows have no formal generation positions.

## Replay a frozen controller

Use a new output directory outside the repository. Example from its root:

```console
python -B analysis/transfer.py --replay P01 E1 --out ../transfer-P01-E1-replay
```

The replay writes a newly labeled trajectory and `replay.json` there. It compares the full force plans, both states, the force request and the applied force against the corresponding archived trajectory with absolute tolerance 10⁻⁶, as well as step count and terminal verdict. The [recorded companion check](replay_check.json) reproduced all 120 P01/E1 steps with maximum numerical difference zero. It exercises the archived numerical code and frozen candidate in a local Python process. The historic operating-system accounts and network dispatch do not participate in the replay.

The [environment record](protocol/environment.json) gives per-worker Python/platform and the library versions from offline acceptance and portable replay. The original formal worker records omit the numerical-library versions on each invocation. The service name and generation settings are registered, while a versioned provider-side model snapshot was unavailable. The three candidates per target/condition limit generalisation.
