# Implementation plan: "How sure is the model?" tab

This brief is self-contained: it is written for someone who has not seen the discussion that led to it. Read `documentation/decisions/known mistakes comparison.md` first: it says what was decided and why.

## Context

- A Streamlit dashboard for student advisors (non-technical users).
  - It predicts the dropout risk of new students with a random forest ("Stage 1B").
  - It explains each prediction with CIU (Contextual Importance and Utility, `py-ciu`) over 7 feature groups called **areas** (coalitions): Money, Course choice, Prior education, Age & entry route, Study programme, Personal background, Economy.
  - Risk bands come from the staying score: high < 0.35 ≤ medium < 0.65 ≤ low (`src/advisor.py`, `STAY_BANDS`).
- **The "new students" are the 885 test-set students.** Their real outcome is in `cohort.dropped_out`; until now it was used only for validation.
- Each student page (`app/page_student.py`) has 4 tabs. The 4th, **Compare** (`show_compare`), compares the student with a similar student from another risk band. **It gets replaced completely** by the new tab described below.
- Code layout:
  - `app/core.py`: computation, no UI;
  - `app/charts.py`: Plotly charts;
  - `app/wording.py`: turns numbers into sentences;
  - `app/ui.py`: Streamlit helpers (`risk_card`, `factor_cards`, `link_button`);
  - `app/texts.toml`: **all UI text lives here, none in the code**.
- Everything needed is already saved in `models/advisor.joblib`, which `core.Advisor` loads. No retraining is needed. Relevant fields:
  - `adv.cohort`: index = student number 0..884. Columns: `score`, `risk` ('high' / 'medium' / 'low'), `dropped_out` (bool), `main_problem`, `main_strength` (area names, or NaN).
  - `adv.cohort_ciu`: long format. Columns: `student`, `concept` (area name), `CI`, `CU`, `Cinfl`, `ymin`, `ymax`. These values are identical to what `adv.coalition_ciu(adv.student(i))` returns (verified), so either can be used.
- Python: `C:/Users/Legion/miniconda3/envs/xai/python.exe` (has all packages). `.claude/launch.json` has a preview config `advisor-app` (Streamlit on port 8502).

## What to build

Rename the tab to **"How sure is the model?"**. It has three sections, from top to bottom.

### 1. Overall rate for the student's band

A 10×10 icon grid plus one sentence: "Of 100 students rated *high risk*, 83 dropped out and 17 stayed."

The numbers come from `adv.bands_1b[level]` (`dropout_rate`, `stay_rate`), rounded to whole students out of 100. Expected values:

| Band | Dropped out (of 100) |
|---|---|
| High | 83 |
| Medium | 33 |
| Low | 11 |

### 2. Reliability for this student's group

- **Group:** test students in the same band with the same main driver.
  - The driver is `main_strength` for low risk and `main_problem` for medium and high risk.
  - The student's own driver comes from `adv.cohort.loc[i]`.
- **Sentence:** "This student's high risk comes mainly from **Personal background**. Of 100 students like this, 53 dropped out."
- **Tone:**
  - When the group's dropout rate differs from the band's by **10 or more percentage points**, show it as a warning: the model is less sure here (or, if the gap goes the other way, more sure).
  - Otherwise, one calm line saying the model is about as reliable here as for the band overall.
- **Small groups:** if the group has fewer than **15** students, or the driver is NaN, show only a short line that there is not enough data for this group.
- **Expected values** for sanity-checking (n, dropped):
  - High: Money (96, 0.90), Age & entry route (21, 0.76), Personal background (17, 0.53), Prior education (10 → too small).
  - Low: Money (339, 0.11), Personal background (24, 0.08), Age & entry route (16, 0.19).
  - Medium: Study programme (107, 0.35), Age & entry route (104, 0.34), Economy (43, 0.28), Prior education (30, 0.40), Personal background (20, 0.35), Course choice (19, 0.26).

### 3. "Is this difference enough to trust the model for this student?"

This section is a heading with that exact question, then a comparison with the most similar student whose outcome went the other way.

- **Candidate pool:** test students in the **same band** as student `i`, excluding `i`:

  | Band | Candidates | Pool size |
  |---|---|---|
  | Low | `dropped_out == True` | 42 |
  | High | `dropped_out == False` | 25 |
  | Medium | `dropped_out == False` (a similar student who stayed) | 237 |

- **Distance** (decided, do not change): for each candidate b, over the 7 areas k, with a = student `i`:

  ```
  D(a, b) = Σₖ ( CIₐ,ₖ × (CUₐ,ₖ − CU_b,ₖ) )²
  ```

  This is the sum of squares of py-ciu's contrastive CIU (`contrastive_ciu`, which computes `CI_a × (CU_a − CU_b)`). That is exactly what the existing comparison chart draws, so the lowest D means the flattest comparison graph.
- **Sorting:** ascending by D. Show the closest candidate, with a **"Show another similar student"** button that steps through the 5 closest (keep the position in `st.session_state`, keyed by student).
- **Anonymity:** the comparison student is shown **without a number and without a link**, labelled "Student from the test data". Show their risk band and their **real outcome** ("Dropped out" / "Stayed").
- **Reuse:** `adv.compare(row, other)` and `contrast_block(...)` for the area cards and chart, plus the existing "Look closer at" pills that drill into one area (`adv.compare(row, other, area)`).
- **Anonymous wording:** the texts currently say `#{a}` / `#{b}`. Change them to "this student" / "the other student":
  - `[compare.sentence]` in `texts.toml`, used by `wording.compare_sentence`;
  - `[charts.compare]`, the axis labels of `charts.contrast`.
- **Summary line:**
  - If every area's |contrast| is below 0.05 (the "About the same" threshold, `[ciu.thresholds] contrast` in `texts.toml`), say so plainly: "The model saw both students almost the same way, but it was wrong about the other student." This happens for about half to three-quarters of students.
  - Otherwise, name the one or two areas that differ.
- **Medium wording:** for medium risk, describe the other student as "a similar student at medium risk who stayed", not as a mistake.
- **Wording rule:** never present the bars as the *reason* the other student's outcome was different. The model predicted the same for both; the difference came from something the model cannot see.

## Steps

1. **`app/core.py`**
   - In `__init__`, pivot `cohort_ciu` into two student × area tables (`CI`, `CU`) once.
   - Add `known_mistakes(i, level, n=5)`: the candidate indices sorted by D.
   - Add `group_reliability(i, level)`: returns `{'driver', 'n', 'dropout_rate'}`, or `None` when the group is too small or the driver is missing.
   - Remove `similar_students` and `SIMILAR_FEATURES` if nothing else uses them (grep first). Keep `compare`.
2. **`app/charts.py`**
   - Add `icon_grid(dropped, level)`: 100 markers in a 10×10 grid, dropped vs stayed in two clear colours, plus a legend. Use the existing colour constants.
   - Update `contrast(...)` so it no longer needs a student number.
3. **`app/wording.py`:** helpers for the "out of 100" sentence, the group sentence (with its tone) and the summary line, plus the anonymous `compare_sentence`.
4. **`app/texts.toml`:**
   - Rename the `compare` tab to "How sure is the model?" in `[student.tabs]`.
   - Replace `[student.compare]` with a new section holding all the new texts.
   - Update `[compare.sentence]` and `[charts.compare]`.
5. **`app/page_student.py`:**
   - Replace `show_compare` with `show_reliability(adv, row, i, detailed)`, showing the three sections in order.
   - Keep the simple/detailed behaviour of `contrast_block`.
   - Remove imports that are no longer used.
6. **`README.md`:** update the Compare row in the tabs table.
7. **Do not** edit `Todo.md` (it has uncommitted changes of the user's), and do not commit unless asked.

## Checking

1. Write a short script that loads `core.Advisor` and prints, for one low, one medium and one high-risk student:
   - the band sentence numbers;
   - the group reliability;
   - the top 5 known mistakes with their D;
   - the per-area contrasts of the closest one.

   Compare them with the expected values above.
2. Start the app with the preview config `advisor-app` and open one student per band (URL `?risk=<level>&student=<i>`). Check that:
   - all three sections render;
   - the "all About the same" summary appears for some students;
   - "Show another similar student" and the area drill-down work;
   - no student number of the comparison student appears anywhere;
   - the browser console and the server logs show no errors.
3. Take a screenshot of the tab for one high-risk student.
