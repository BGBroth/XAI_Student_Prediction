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
| Actionable levers | Tuition fees up to date, Debtor, Scholarship, and whether the student got their first-choice course (Application order = 1). The course itself is **not** changed. |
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
| Course choice | Application order (1 = first choice) | Actionable | yes |
| Prior education | Previous qualification, Previous qualification (grade), Admission grade | Context | yes |
| Age & entry route | Age at enrollment, Application mode | Context | yes |
| Study programme | Course, Daytime/evening attendance | Context | yes |
| Personal background | Marital status, Gender, Nacionality, International, Displaced, Educational special needs, parents' qualification & occupation (4) | Context | yes (was hidden at first; opened again so everything can be inspected, privacy to be discussed with the professor). Hide again via `ADVISOR_APP_HIDDEN` in `src/ciu_coalitions.py`. |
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
- Risk bar: one bar per risk group, drawn per column on a shared scale.
- PI chart in py-ciu's overlap style: neutral grey bar = importance (CI), coloured part = CI × CU.
  Only the coloured part has a colour, on a continuous scale by utility (red = holds back,
  yellow = average, green = helps), the usual CIU colours and the same as the landing page. Label at the bar end: the student's value (features) and the
  utility word, e.g. "**No** · holds back"; full sentence on hover.
- Traversal: outlook for every value of one feature on a risk-zone background (line for numbers,
  bars for codes), student's value highlighted. The axis shows risk zones, never raw scores.
- Contrast chart: diverging bars, green = better off, red = worse off than the other student.
- Goal map: subjects passed × average grade, cells tinted and labelled by risk zone, peers marker.
- Colours: red / amber / green always mean bad / in between / good (risk, utility, comparisons); everything else blue or grey.
- **Done:** all charts checked on students 380, 9, 29 vs 22 on a scratch page.

### 6. Page 1: New Students (landing)
- Three tinted columns, one per risk group: bar with the number of students (same scale in all three,
  so bars and buttons line up), name, historical dropout rate and a button in the risk colour.
  Colours via CSS on the `st-key-<key>` classes (`ui.risk_colors`).
- Navigation keeps the page in the URL (`?risk=high&area=Money&student=90`), so reload and back links work.
- **Done:** clicking "Show students" opens the group page.

### 7. Page 2: Risk group
- Segmented control with the main problems and counts (main *strength* for low risk), area description below.
- Student table (course, age, admission grade, tuition, debt, scholarship), highest risk first;
  clicking a row opens the student page. The main problem column is only shown under "All".
- **Done:** high → Money (96) → student #90 → back to the filtered group; low risk shows strengths.

### 8. Page 3: Student – Why
- Profile header: tinted risk card + four cards grouped like the CIU areas (Money, Prior education,
  Age & entry route, Study programme). No personal details, no economy.
- Three tabs: **Why this risk?**, **What can help?**, **Next semester**.
- Why: **What you can work on** (Money) on top with best-case sentence, **Background** below, each as
  PI chart + sentences. All CIU charts share one scale (importance 0..1) and one label width, so bars
  can be compared across charts.
- "Look closer at" pills → feature PI of that area (+ best case per feature for Money) → "How does the
  outlook change with" pills → traversal. Personal background can't be opened.
- Low-risk students get the same view; the sentences already read "helps this student".
- **Done:** 380 (Money → Tuition → traversal: "No" in high risk, "Yes" reaches low risk), 22, 33, 9.

### 9. Student – What can help (what-if)
- Four toggles (tuition paid, owes money, scholarship, got first-choice course), starting at the student's
  real values. First choice off = the student's own choice no. (2nd choice if they had the 1st).
  Effect of first choice in the model is small: over 284 students not on their first choice the
  score rises by 0.008 on average (126 up, 60 down).
- "Now" and "With these changes" risk cards, then the Money feature chart for the changed student.
- **Done:** 380 with tuition paid and no debt goes from High to Low risk.

### 10. Student – Next semester
- Goal map for the what-if student (note shown when toggles changed), with similar students who stayed.
- Course 171 (no 1st-semester data): info text instead of the map.
- **Done:** 380's map turns mostly low risk with the what-if changes; 33 (course 171) shows the info text.

### 11. Student – Compare
- Fourth tab on the student page. Choose a risk group (default: low risk), then a student from it.
- The list is sorted by similarity in what cannot be changed (age, admission grade, previous grade,
  same course), so the comparison mostly shows differences the advisor can act on.
- Contrastive CIU per area (`CI_a × (CU_a − CU_b)`, py-ciu's `contrastive_ciu`): green = this student
  is better off, red = worse off, plus one sentence per area and a summary ("differ most in Money").
- Drill-down into an area shows the features with both values, e.g. "Tuition fees paid (No vs Yes)".
- A link opens the other student's page.
- **Done:** 29 vs the most similar low-risk student (#539, same course, age 19): biggest gap is Money
  (tuition, debt, scholarship all worse), then Prior education.

### 12. Review and polish
- Removed unused helpers and texts; all UI text is in `texts.toml`.
- Speed: everything for a student the app has not seen before takes under 1 s (area CIU 0.3 s,
  comparison 0.2 s, the rest less), so no extra precomputing or caching is needed.
- Still to do with the team: a wording pass (advisor language, as little text as possible) and a
  decision on first-choice course as a lever (see open points).

## Open points
- First-choice course: in the data, students on their first choice dropped out *more* often, so the
  "Got first-choice course" switch often goes against what an advisor expects. Ask the professor how
  to handle such features (keep with a note / information only / remove).
- Course choice has little influence (median importance 0.04) but is still the "main problem" for 19
  medium-risk students where nothing else holds them back. A minimum influence for "main problem"
  would fix that.
