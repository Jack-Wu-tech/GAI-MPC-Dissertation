# Six-angle cart-pole holdout

Table 6.2 counts executions. Four previously developed controllers each ran once from each of six starting pole angles, giving 24 candidate–start pairs. All 24 reached the end of 250 steps and passed the physical task A and the historical method check B v1. The formal three-layer result of 0/9 counts final submissions that passed jointly on all four formal starts. The two studies used different candidates, protocols and denominators.

## Reproduce the table

From the repository root, run `python analysis/holdout.py` with the Python standard library. The script checks candidate, design, task, contract, judge and trajectory bytes. It reads the last recorded cart position and pole angle and takes the largest absolute force request over each trace. For each controller it takes the maximum of each quantity independently across the six starts. It also prints the force series for Figure 6.1 and recomputes the historical controller-call timing pool.

## What is archived

* [The portable execution index](index.json) records the historical manifest and results hashes and binds each group and state to its frozen source, the loaded source hashes, the archived judge and the corresponding CSV. The archived run identifier repeats across all six conditions within a group. Use the group, state ID and trajectory digest together.
* [Frozen candidates](candidates/) contain the exact model, controller and design bytes identified by the manifest. Each group uses its frozen second submission. [Configuration](config/) contains the exact registered public contract, validator and base task. [Six task files](tasks/) supply the actual initial states and success criteria. All six start at zero cart position and zero velocities. Initial angle takes values ±0.06, ±0.10 and ±0.14 rad. The sampling period is 0.02 s.
* [Original verdicts and traces](runs/) contain 24 byte-for-byte `judge.json` files and 24 `trajectory.csv` files. The index contains a field-selected extract from the run archive and records the SHA-256 of each full source `run.json`. Paths are portable in the extract. A/B come from the historical judge. B v1 checked declarations and recognised run evidence. These verdicts do not establish per-step identity between the solver return used inside the controller and the applied action.

These six initial angles test reuse on one fixed plant. The archived design specifies zero generation calls and zero feedback during the holdout. Generalisation to other plants or to a wider range of angles remains unmeasured.
