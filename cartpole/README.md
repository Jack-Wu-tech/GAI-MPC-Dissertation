# Formal cart-pole experiment

Chapter 4 compares three development conditions across three blocks, T1–T3. The simulator starts with the cart at rest at the origin and the pole displaced from upright. The acceptance task asks the controller to balance the pole and return the cart to the origin under a 10 N force limit. The study assigned one stopping candidate to each block and condition. The four registered evaluation angles were +0.08, −0.08, +0.12 and −0.12 rad in e1–e4 order. The development case used +0.12 rad.

## What each generation received

| Condition | Information and opportunity | Evidence |
| --- | --- | --- |
| L1 | One request with the public task, plant equations, interface and deliverables. | `generation/T*-L1/request.json` |
| L2 | One independent request with the task and nine frozen passages retrieved by three fixed queries. | `generation/T*-L2/request.excerpts-omitted.json`, [passage identifiers and line ranges](retrieval_sources.json) |
| L3 | The same block's L2 submission became the parent. Each of two new requests included the task, the same passages, the parent candidate and the authorised development feedback. | `generation/T*-L3-r*/request.excerpts-omitted.json` and the adjacent `parent_dev_judge.json` |

The recorded settings were `deepseek-flash`, thinking disabled, high effort and a 16,384-token output limit. The exact provider-side model revision is unknown. Each block used both revision opportunities. Four requests conveyed the two A/B outcomes alone, counting an empty reasons list as adding no information. The other two included a declaration diagnostic, with a step-zero runtime diagnostic in one of those two. No revision request delivered the trajectory, numerical errors or a recognised-evidence step count. The six original development judges are separate files so readers can compare what the evaluator observed with what the model received. The initial T1 development judge left its submission field empty. Its run ID embeds the parent submission ID and the original request records the received feedback.

## Reading the records

| Path, relative to this directory | Contents and provenance |
| --- | --- |
| [generation_index.json](generation_index.json) | Twelve unique generation records with parent IDs, source locations, frozen-file hashes, request duration and usage. The original project paths are identifiers for the source archive. The portable files sit under the label given in each record. |
| `generation/<label>/` | `response.sse` contains the original provider response stream. `accepted.txt` is the exact text accepted by the freeze store. The two request filenames above identify complete or redacted bodies. |
| `candidates/<label>/` | The model module, controller module, design and candidate-authored receipt are exact frozen bytes, including original line endings. A candidate-authored receipt describes its submission. The host index binds the bytes that entered evaluation. |
| [case_index.json](case_index.json) | Maps each case to its submission, run ID, original archive directory, original run/launcher hashes and stored file hashes. |
| `runs/formal/<label>/<case>/` | Thirty-six recovery evaluations of the nine stopping candidates. The L3 stopping candidate in each block is revision 2. |
| `runs/intermediate_r1/<label>/<case>/` | Twelve supplementary evaluations of the three first revisions. T3 revision 1 passed A at e1–e3. Each of its four cases failed B. |
| `runs/researcher_sign_change/T2-L2-sign-only/<case>/` | Four additional evaluations of the researcher intervention. The baseline side of each pair reuses its formal T2-L2 case. [Source diff](candidates/T2-L2-sign-only/change.diff), [derivation hashes](candidates/T2-L2-sign-only/provenance.json), [archived numerical comparison](candidates/T2-L2-sign-only/recorded_comparison.csv). |
| `tasks/e1.json` … `tasks/e4.json` | Byte-exact task configurations. Each run records the hash of the task it used. |
| [protocol_summary.json](protocol_summary.json), [protocol_v1.py](evaluation/protocol_v1.py), [runner_source.txt](evaluation/runner_source.txt) | Historical registration and evaluator fingerprints, byte-exact B v1 validator and inspection copy of the original runner. The runner rendering replaces local installation directory literals. Its original SHA is in the protocol summary. |

**Request provenance.** L1 files preserve the source bytes. The L2/L3 copies retain the actual message structure, public task, parent and feedback text. A labelled placeholder replaces a common block of nine retrieved excerpts, whose redistribution rights have not been established. The delivered block occupies 3,538 UTF-8 bytes. Its digest, each complete original request digest and each staged request digest are recorded. [retrieval_sources.json](retrieval_sources.json) retains the original query, source filename, section and line range for all nine passages. Complete independent regeneration of precisely the delivered L2/L3 inputs would require the original excerpts. The archived message-start event identifies the provider response. The upstream HTTP request ID was unrecorded.

**Run provenance.** Every case directory contains the original `judge.json` and `trajectory.csv`. Its `run.portable.json` reproduces the original object with the worker process block and the two machine-specific candidate file paths removed. Model hashes, controller hashes, task hashes, acceptance fields and trajectory hashes remain in that copy. A header-only CSV indicates that the original run produced zero actions. Early runs and development judges carry a different purpose from the 36 final evaluations. The initial batch attempted eight premature finals in the coordinator process. The formal statistics here use the independent recovery evaluations after all blocks froze. The continuation reused three original T1 generations, then added nine requests.

## Recalculate the results

From the repository root, run:

```shell
python -B analysis/cartpole.py
```

The script uses the Python standard library, reads archived files and exits nonzero if a comparison fails. It verifies the four-file submission hash, loaded-module hashes and CSV digests, reassembles every response from its text deltas and compares the final stream usage with the generation ledger. Four usage components enter the total once each: uncached input, cache creation, cache read and output. Request wall duration comes from the freeze record. L3 adds six requests to the three L2 parents. Across the experiment the 12 unique requests cost 122,285 tokens and 280.25 s. Totals use the unrounded durations.

The A calculation combines the full-run peak-angle limit with terminal position, angle and velocity thresholds, the joint settling window, input bounds and solver status. These task files require the final 50 samples to meet the settling criteria. B v1 checked a module-level `MPC_IMPL` declaration and evidence returned under `info.evidence` (or one further nested `info`). It required at least one recognised online or offline evidence step and no protocol errors. The checker reconstructs B from the archived declaration checks and evidence counts. The CSV omits the per-step Python information dictionaries, and B v1 did not compare each solver's first action with the controller request. A pre-action candidate failure triggered A fail and B not evaluated.

Times in the CSV identify the beginning of the interval, while the same row records the state after applying its force. The last row labelled 4.98 s contains the state after 5 s. In the T3 e1 example the first revision re-entered the cart tolerance band at the archived label 1.52 s. `solve_ms` measures the full `controller.step()` call, in milliseconds. The intervention uses the median and nearest-rank P95. No controller timing enters A or B. The script compares its intervention calculations to the eight archived baseline/intervention rows and checks that the only changed byte sequence is the added minus sign. The sign change is a researcher intervention outside the generation-cost ledger.

The seven completed stopping candidates generated 7,000 recorded controller calls across four angles, including 4,140 longer than 20 ms. Six stopping candidates satisfied the upright subcriterion at every angle but exceeded the cart-position tolerance. T2-L2 exceeded the full-run peak-angle limit. T2-L1 stopped during import and T3-L3 revision 2 stopped at the first controller step. None of the nine stopping candidates passed A and B at all four angles. The experiment compares workflows, with additional model calls and feedback bundled in L3.
