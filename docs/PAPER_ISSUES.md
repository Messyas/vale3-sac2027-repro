# Resolved reproduction findings

The author confirmed and corrected the manuscript without changing the protocol.

| Finding | Classification | Resolution |
|---|---|---|
| Earlier PF/Tree and small PF/Forest differences | Reference generated in a different environment | Replace the exploratory reference with an independent original-code execution in the pinned Linux environment; retain the earlier values in the revision audit |
| kNN classification differences | Platform dependence in default neighbor ties | Define pinned Linux as canonical; keep native Windows as sensitivity; do not add a tie rule |
| Published concentration diagnostics | Implementation error in the published descriptive calculation | Use the primary eligible training windows; report mean half-width 7.6 percentage points and expected outside counts 0.0, 0.1, 2.5 and 2.9 |
| PF/Ridge and PF/OLS F1 | Corrected publication rounding | Directly round 0.291497975708502 to 0.291 |
| PF/OLS R-squared | Corrected publication rounding, separately confirmed | Report -22.5% for -22.5484437% |
| Student mass interpretation | Clarified definition | Use 0.559267 within the fitted Student reference's own standard deviation |
| Cumulative-error figure and its paragraph | Removed from revised manuscript | Do not regenerate the removed figure |
| Palhares 2025 reference URL | Removed from revised bibliography | Do not include the removed URL in the paper map |

The locally supplied PDF is an older manuscript snapshot (SHA-256 `3b50359c32ad5fd78776d4b747eeaf1c5baa553a6063972a4ea82595db5530dc`). It still contains superseded values and an outside-band expression without the factor two. The author explicitly confirmed that the revised expression has that factor. This is a version mismatch, not a remaining discrepancy in the corrected protocol. The old PDF was not edited or bundled.

The reference revision log and original-code investigation evidence are retained under `docs/validation/`. Current numerical results are reported in `docs/VALIDATION.md`.
