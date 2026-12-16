# Compare tab: known mistakes instead of peers

**Decision:** The Compare tab no longer compares a student with similar students from other risk groups. It becomes **"How sure is the model?"** and shows where the model can be wrong:

1. **The rate for the band**, e.g. "Of 100 students rated high risk, 83 dropped out and 17 stayed."
2. **The rate for the student's group:** students in the same band with the same main driver (the area that drives their risk most). Example: high risk driven by Money means 90 of 100 dropped out; high risk driven by Personal background means only 53 of 100 did.
3. **A similar student the model got wrong**, compared with contrastive CIU under the question *"Is this difference enough to trust the model for this student?"*

**Why:** The advisor has no ML background. Comparing with peers did not tell them how far to trust the prediction. Real mistakes of the model do.

**Where the mistakes come from:** The test set (885 students). The model never saw these students, so its predictions and its CIU explanations of them are honest. We have no production data, so the test set also stands in for the "new students" in the app. That is why the comparison student is shown anonymously, as "Student from the test data". On the training set the random forest has memorised the outcomes, so it shows almost no mistakes there.

| Band | Comparison student | Pool |
|---|---|---|
| Low | similar student who dropped out | 42 |
| Medium | similar student who stayed | 237 |
| High | similar student who stayed | 25 |

**How "similar" is measured:** We pick the student whose comparison graph is flattest. The graph shows one bar per area *k*: `contrastₖ = CIₐ,ₖ × (CUₐ,ₖ − CU_b,ₖ)`, where a is the advisor's student and b the candidate. Only CU_b depends on the candidate, weighted by how important the area is for student a. So the distance is

```
D(a, b) = Σₖ ( CIₐ,ₖ × (CUₐ,ₖ − CU_b,ₖ) )²
```

The sum of squares punishes one big difference more than several small ones. With this distance, 46% (high), 75% (low) and 65% (medium) of students get a comparison where every area is "About the same", and none has a "Clearly different" area.

**Alternatives we tried and dropped:**
- Distances on raw features.
- Distances on [CI, CU] vectors (unweighted, and weighted by importance).
- Distances on influence vectors `CI × (CU − 0.5)`. Influence also counts importance differences that the graph never shows, so its matches look less alike in the graph.

**Known limit:** The distance only uses student a's importance, never b's. Importance varies a little between students: for the chosen pairs, the largest gap in one area is typically about 0.13. But the graph computed from b's side is just as flat (largest bar typically 0.045–0.061), so this doesn't matter in practice.

**Personal background** stays in, because it is where the model is least reliable. It can be collapsed with `ADVISOR_APP_HIDDEN` in `src/ciu_coalitions.py` if the professor asks for it.

**Caveat for wording:** The model predicted the same for both students, so the small differences did not *cause* the different outcome. Something the model cannot see did; the mistaken students usually surprised everyone in their first-semester exams. The texts must not present the bars as the reason the other student dropped out or stayed.
