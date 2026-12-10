# Asset audit and redistribution scope

The research archive was checked on the Windows host. Portable paths in this repository identify the selected artifacts. The original model service was named `deepseek-flash`; an immutable provider-side revision was unavailable.

| Material | Source and selection rule | Audit finding |
|---|---|---|
| Academic baseline | Reviewed (2), Appendix A.5; original v3 ZIP retained intact | 93 pages; 29 listed file hashes plus the checksum file in the ZIP. Exact PDF and ZIP digests are in the README. |
| Formal generation | Twelve positions from the generation ledger: three historical T1 requests and nine continuation requests | Each source request body and prompt matched the frozen metadata. Text chunks from all twelve SSE streams reproduced the accepted response bytes. Windows text exports differed by newline encoding. All twelve sets of four submitted files matched their freeze manifests. Twelve distinct response-message IDs existed; upstream HTTP request-ID fields were null. |
| Formal cart-pole and intermediate runs | Formal recovery selected nine stopping submissions and three first revisions | Checked the archived run, judge, trajectory and launcher hashes and actual controller/model loads for 36 final cases and 12 intermediate cases. The eight early v4 outcomes were excluded. In v4 those early evaluations had also run in the coordinator process. |
| T2 single-sign intervention | The frozen T2-L2 parent plus one minus sign in the angular-acceleration input coefficient | Verified the four new per-case records, hashes and trajectory lengths. The four original T2-L2 trajectories were reused as controls. The derivative is a researcher-created object. |
| Constraint transfer | Twelve candidate IDs from the formal freeze manifest, selected from a private host area that also contained rehearsal runs | Twenty-four CSVs, 24 plan archives and associated per-call metadata. Across 1,921 completed steps both maximum action differences were 0 N; two all-NaN failed-attempt slots produced no applied force. |
| Six-angle holdout | Four second submissions selected before the holdout; six signed initial angles per controller | Checked original candidate and task hashes and 24 run/judge/trajectory sets. All completed 250 steps and passed A/B v1. |
| Earlier reference runs | Eight historical cases, including a reference MPC and a rule controller | Task and judge digests agree with the formal experiment. The reference runner digest differs. Use these records as a historical comparison. |

## Distribution decisions

Researcher-authored analysis, historical model output, frozen executable bytes, researcher interventions and infrastructure evidence have different origins. Study-specific README files identify the form in which each is available. For restricted retrieval excerpts, consult the cart-pole documentation. Local operating-system permissions, user accounts, credentials, private launch receipts and host databases stay in the controlled source archive. Portable extracts may retain an original source hash while having a different digest in the release manifest.

This is a private dissertation companion. No blanket third-party redistribution or open-source licence is asserted. The research group should review rights and approve the materials before any change in repository visibility.
