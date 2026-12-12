# Advisor Frontend – Build Plan

A fresh Streamlit app for a student advisor. Built on the Stage 1B model (new students) and the
Stage 2 model (after the 1st semester). Explanations use **CIU only** (no SHAP).

## Decisions

| Topic | Decision |
|---|---|
| Users | Student advisors with no XAI background. Desktop only. |
| Wording | "New Students", "subjects passed", no "CI"/"CU" anywhere in the UI. |
| Framework | Streamlit + Plotly. No separate backend. |
| Explanations | CIU everywhere: coalition PI → feature PI inside a coalition → traversal of one feature. |
| Grouping | Students in a risk group are grouped by their **main CIU problem**: the coalition with the most negative contextual influence (`Cinfl`). |
| Actionable levers | Tuition fees up to date, Debtor, Scholarship. The course is **not** changed. |
| Next semester | Only the existing goal map (subjects passed × average grade) with similar peers. No presets. |
| Compare | Contrastive CIU between two students (`ciu.CIU.contrastive_ciu`: `CI_a * (CU_a - CU_b)`), not two PI plots side by side. |
| Personal data | Personal details (gender, nationality, parents, …) are not shown individually. Age, admission grade and other things the advisor knows are shown and can be traversed. |
| Theme | Blue main colour. Red / amber / green only mean risk. |
| Texts | All UI texts and labels live in `app/texts.toml`, not in the code. |
| Speed | Models are trained once and saved. Further optimisation only if the app is slow. |
| Code style | Minimal and readable, little error handling, no extensive tests. |

## Proposed coalitions (to confirm in step 1)

| Coalition | Features | Container | Drill-down |
|---|---|---|---|
| Money | Tuition fees up to date, Debtor, Scholarship holder | Actionable | yes |
| Prior education | Previous qualification, Previous qualification (grade), Admission grade | Context | yes |
| Age & entry route | Age at enrollment, Application mode | Context | yes |
| Study programme | Course, Daytime/evening attendance, Application order | Context | yes |
| Personal background | Marital status, Gender, Nacionality, International, Displaced, Educational special needs, parents' qualification & occupation (4) | Context | **no**: one bar only, details hidden |
| Economy | Unemployment rate, Inflation rate, GDP | Context | yes |

Personal background stays in the model and in CIU, so the explanation stays honest (the advisor sees
*that* it matters), but the individual features are not shown.

## Steps

Each step ends with something that can be run and looked at.

### 0. Setup
- Install `streamlit` in the conda env `xai` (py-ciu, plotly, joblib are already there).
- Create `app/`, `models/` (git-ignored) and `.streamlit/config.toml` with the blue theme.
- Move `advisor_pipeline.py` into `src/` (it uses relative imports) or retire it once the new core replaces it.
- **Done when:** `streamlit run app/app.py` shows an empty blue page.

### 1. Coalitions
- Add the advisor coalitions above to `src/ciu_coalitions.py` as a new variant.
- Check them on 3–4 benchmark students (9, 2, 380, 29, 22) in a notebook: are the CI values plausible?
- **Done when:** the team agrees on the coalitions.

### 2. Train and save
- `app/train.py`: trains Stage 1B and Stage 2 (reuse `get_stage_model_and_testset`) and saves
  `models/advisor.joblib` (~6 MB): models, encoders, raw train/test rows, staying scores.
- Also computes the coalition CIU for all 885 new students, their main problem and main strength
  (most negative / most positive `Cinfl`): the landing page needs it for every student.
- Not saved, built in `core` at load instead: the CIU object (its predictor is a closure and can't
  be pickled; rebuilding is instant), risk-band stats and per-course Semester 1 profiles (cheap).
- Students are numbered 0..884 in test-set order, the same numbers as in the notebooks (9, 380, …).
- **Done:** `python app/train.py` takes ~4.5 min; loading the bundle takes ~7 s including imports.

### 3. Core logic (`app/core.py`, no plotting)
Ported and trimmed from `advisor_pipeline.py`, as one `Advisor` class (the app wraps it in `st.cache_resource`):
- `student(i)`, `score(row)`, `risk(score, stage)`: risk level + historical stay/dropout rate.
- `group(level, main_problem)`: students of a risk group, highest risk first.
- `coalition_ciu(row)`, `feature_ciu(row, area)`, `traverse(row, feature)`.
- `with_changes(row, {...})`: what-if copy of a student; then `score` / `coalition_ciu` on it.
- `sem1_grid(row)` and `similar_peers(row)` for the goal map (Course 171 has no Semester 1 data → `available: False`).
- `compare(row_a, row_b, area=None)`: contrastive CIU per area or per feature inside an area.
- **Done:** checked on students 9, 380, 22, 29. Coalition CIU takes ~0.2 s live. Example: student 380
  with tuition paid and no debt goes from high risk (0.33) to low risk (0.91).

### 4. Texts (`app/texts.toml` + `app/wording.py`)
- `texts.toml`: risk group labels and history, area names and descriptions, labels of the shown
  features, CIU sentence templates and thresholds, compare sentences. Feature *values* still come
  from `src/codebook.py` (data, not wording). Page texts are added together with each page.
- CIU in words: importance (CI) in 3 levels sets the adverb (slightly / clearly / strongly),
  utility (CU) in 3 levels picks the sentence (holds back / about average / helps).
  Example: "**Money** strongly holds this student back."
- Best case for actionable areas/features: risk level at the area's best value (`ymax`), e.g.
  "If this were at its best, the student would be at **Low risk**."
- Compare: "In **Money**, #29 is clearly worse off than #22." (size of contrastive CIU in 3 levels)
- `wording.py`: small functions that fill these templates; `core` stays free of UI text.
- **Done:** checked on students 380, 9, 22 and 29 vs 22.

### 5. Charts (`app/charts.py`, Plotly)
- Risk overview (three groups with counts).
- PI chart: one bar per coalition/feature, length = importance, colour = utility, with a sentence next to it.
- Traversal: score over all values of one feature, student's value marked.
- Contrast chart: diverging bars "better / worse than the other student" per coalition.
- Goal map: subjects passed × average grade with risk zones and similar peers.
- **Done when:** every chart renders for student 9 on a test page.

### 6. Page 1: New Students (landing)
- Three cards High / Medium / Low with number of students and historical dropout rate. One button each.
- **Done when:** clicking "High risk" opens the group page.

### 7. Page 2: Risk group
- Sub-groups by main problem as cards ("Money: 62 students", …), then the student list of the chosen sub-group.
- **Done when:** clicking a student opens the student page.

### 8. Page 3: Student – Why
- Profile header: age, admission grade, programme, attendance, money status (no personal details).
- Risk badge with historical rate.
- **Actionable** container (Money) on top, **Context** container below, each as PI chart + sentences.
- Click a coalition → feature PI inside it → pick a feature → traversal.
- Same view for low-risk students, text phrased as "what keeps this student safe".
- **Done when:** the full drill-down works for benchmark students 9, 380, 22.

### 9. Student – What can help (what-if)
- Three toggles: tuition up to date, debtor, scholarship.
- Shows risk before → after and the updated Money/coalition explanation.
- **Done when:** fixing tuition for student 380 visibly changes risk and explanation.

### 10. Student – Next semester
- Goal map for the current (what-if) profile with similar successful peers.
- **Done when:** the map updates when the what-if toggles change.

### 11. Student – Compare
- Choose a risk group, then a student from it.
- Contrastive CIU per coalition + one-sentence summary ("differs mainly in Money"), drill-down into a coalition.
- **Done when:** comparing student 29 with a low-risk student shows the main differences.

### 12. Review and polish
- Wording pass with the team (is everything in advisor language, as little text as possible?).
- Check the flow: always one obvious next action per screen.
- If something is slow: precompute more, cache what-if results.

## Open points
- Final coalitions (step 1), especially where Age and Application order belong.
- Can "Personal background" be a main problem for grouping? Default: yes, labelled as such.
- Contrastive CIU uses the CI of the selected student: check in step 3 that the result reads naturally in both directions.
- How long coalition CIU takes per student (affects step 2 and the what-if in step 9).
