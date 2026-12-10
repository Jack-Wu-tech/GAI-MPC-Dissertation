# From a dissertation claim to its evidence

Page and table numbers follow Reviewed (2). The result of an individual execution belongs to its frozen submission and initial condition. Intermediate revisions, research interventions and engineering fixtures have separate roles.

| Paper item | Start here | Verification |
|---|---|---|
| Table 3.1 and §3.2 | [Cart-pole documentation](cartpole/README.md) | Compare request-body records by condition. L1 is a fresh task-only generation. L2 receives nine frozen retrieved passages. L3 receives the L2 parent or its latest revision and the permitted development feedback. |
| Table 4.1; Appendix A.1–A.2 | [Formal trajectories and verdicts](cartpole/runs/formal) | [Cart-pole analysis](analysis/cartpole.py). There are nine stopping submissions and 36 cases, including the eight zero-action cases. |
| Table 4.2 and revision cases | [Cart-pole evidence and source map](cartpole/README.md) | Track the six feedback deliveries to the corresponding revision requests. Four carried the A/B statuses alone; two also carried specific diagnoses. Distinguish what the model received from retrospective four-state results. |
| Table 4.3 | [Cart-pole analysis](analysis/cartpole.py) and [intervention documentation](cartpole/README.md) | Pair four existing T2-L2 baseline CSVs with four new intervention CSVs. The changed coefficient is `th_u = -k_u`. The intervention had zero model calls. |
| Table 4.4 and Appendix A.3–A.4 | [Cart-pole analysis](analysis/cartpole.py) | Twelve unique requests. L3 adds 83,080 tokens and 151.13 s; including the L2 parents gives 104,407 tokens and 213.42 s. Timing of 7,000 completed control calls is separate from model-generation wall time. |
| Table 5.2 and Appendix B | [Transfer archive](transfer/README.md) and [transfer analysis](analysis/transfer.py) | Count all 12 assigned positions. Compare candidate feasible sets in both directions. For the closed loop, match each saved plan's first action to the recorded request and applied force on every completed step. |
| Table 6.2 | [Holdout data](holdout/) and [holdout analysis](analysis/holdout.py) | Four accepted programs × six fixed starts. The run ID alone is insufficient to distinguish the six states of each historical controller. |
| Chapter 6 and Appendix C | [Historical evidence](historical/) | Use the original group definitions and measurement boundaries for robot tasks, paired repairs, the early T2 pilot and reference controllers. |
| Figures 3.1, 3.2, 4.1, 4.2, 5.1 and 6.1 | [Original v3 supplement](supplement/MPC_Companion_v3.zip) | [Reproduction command](analysis/reproduce.py) runs its original render script. Figures 3.1–3.2 are diagrams; the others use recorded or derived plotted values. Figure 4.2 uses the archive's sample labels. |

The old cart-pole B v1 checks declarations and the presence of recognized evidence. It did not instrument the solver return consumed at each step. By contrast, the actuator experiment recorded complete plans, requests and applied forces for the same steps.
