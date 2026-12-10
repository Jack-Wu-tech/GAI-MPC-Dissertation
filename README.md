# Can GAI learn MPC?

Private companion repository for the MSc dissertation *Can GAI learn MPC?* The experiments ask which parts of a controller a language model can deliver when the plant, task and software interface are specified, and what the information and revision budgets buy.

## Reproduce the main results

Use Python 3.10 or later. The pinned environment below was used for the portable data analysis and figures. Install the dependencies once, or use an existing environment with these packages. The verification command runs offline. Choose a **new directory outside the checkout** for its output.

```shell
python -m pip install -r requirements.txt
python -B analysis/reproduce.py --out ../mpc-dissertation-results --replay-cartpole --replay-transfer
```

The command verifies the repository inventory, runs the original v3 supplement, reconstructs tables from archived data and draws six figures. The two flags replay the frozen T2-L2/e1 cart-pole and P01/E1 actuator cases. The output directory contains `cartpole.txt`, `transfer.txt`, `holdout.txt`, `cartpole_replay.json`, `transfer_replay/replay.json` and `verification.json`. For the published display values, open `v3_tables.txt`. Figures are in `figures/`.

## What the experiments found

| Study | Experimental unit | Observed outcome |
|---|---|---|
| Formal cart-pole | Nine stopping programs, three per development condition, each tested at four starts | Programs completing all four runs: 2/3 task only, 3/3 retrieval-assisted, 2/3 after feedback and revisions. Joint four-start A/B v1 passes: 0/9. Twelve unique generation requests, 122,285 tokens, 280.25 s. |
| Researcher intervention | One frozen T2-L2 controller and one one-line derivative, paired at four starts | Reversing the force coefficient eliminated the 1.2 rad peak-angle excursions in all four runs. Terminal position, speed and angle still exceeded their limits. A passed at 0/4 starts. |
| Actuator constraints | Twelve independently generated functions, two targets × two information conditions × three blocks | Five of six task-only functions and six of six functions given a worked example passed the primary set checks and both operating profiles. One pair differed. |
| Earlier cart-pole holdout | Four previously qualified controllers × six specified initial angles | All 24 controller–start combinations passed the historical A/B v1 tests. These are tests of already selected programs; the formal 0/9 counts stopping programs from a separate development batch. |

## Find the evidence

- [Paper tables, figures and data sources](EVIDENCE_INDEX.md)
- [Reproduction levels, versions and limitations](REPRODUCIBILITY.md)
- [Cart-pole records, prompts, costs and intervention](cartpole/README.md)
- [Constraint transfer and action verification](transfer/README.md)
- [Asset provenance and distribution scope](docs/ASSET_AUDIT.md)
- [Published electronic supplement v3](supplement/MPC_Companion_v3.zip)

The published baseline is the 93-page **Reviewed (2)** PDF, SHA-256 `ff2a86a7211ddbc7c2356522bfed169c5df7f89d6233fa588b39905e9fa92724`. Its Appendix A.5 identifies the 57,831-byte ZIP, SHA-256 `5ae9c9ba2c08854bfbfd59246d7a78e0db5c9a813db186841da390f78fb5ec67`. The original PDF is distributed separately by the author.
