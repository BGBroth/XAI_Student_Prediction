# Student Dropout Advisor Frontend (XAI)

A dashboard for student advisors: it shows which **new students** are at risk of dropping out,
**why** (explained with CIU), and **what could help**: paying tuition, clearing debt, a scholarship,
and how well the student needs to do in the 1st semester.

Course project on explainable AI. The explanations are written for advisors without an ML background.

## Setup

With conda (creates the environment `xai-advisor` with Python 3.11 and all packages):

```bash
conda env create -f environment.yml
conda activate xai-advisor
```

After changing `environment.yml`: `conda env update -f environment.yml --prune`.

## Start the app

```bash
python start.py
```

The first start trains the models and computes the explanations for all students (~5 minutes)
and saves them to `models/`. Later starts take a few seconds. The app opens at http://localhost:8501.

Train again, e.g. after changing the coalitions:

```bash
python start.py --retrain
```

## How it works

| Model | When | Used for |
|---|---|---|
| Stage 1B | at enrollment, incl. tuition and debt status | risk of each new student, explanations, what-if |
| Stage 2 | after the 1st semester | goal map: which subjects passed / average grade lead to low risk |

Both are random forests trained on the [UCI dropout dataset](https://archive.ics.uci.edu/dataset/697) (`data.csv`).
The 885 students of the test set are the "new students" in the app.

**Explanations: CIU (Contextual Importance and Utility)** via [py-ciu](https://github.com/KaryFramling/py-ciu).
Features are grouped into areas (coalitions) an advisor understands:

| Area | Advisor can act? |
|---|---|
| Money (tuition, debt, scholarship) | yes |
| Course choice (got their first-choice course) | yes |
| Prior education, Age & entry route, Study programme, Economy | no, context |
| Personal background (family, nationality, gender, ...) | no, context; can be opened (privacy to be discussed) |

For every area: how much it can change the outlook (importance) and how favourable the student's
situation is (utility). Advisors can open an area to see its features and follow one feature across all its values.

**Pages:** New Students (three risk groups) → one risk group, grouped by each student's main problem
(the area that holds them back most; main strength for low risk) → one student with three tabs:

| Tab | What it shows |
|---|---|
| Why this risk? | CIU per area, first what the advisor can work on, then the background; drill-down and traversal |
| What can help? | switches for tuition, debt, scholarship and first-choice course (with automatic recommendation), followed by the 1st-semester study plan, simulator and goal map from the Stage 2 model |
| How sure is the model? | how often the risk level came true (out of 100 test students), for the whole risk level and for students with the same main driver; then contrastive CIU against the most similar test student whose real outcome went the other way, shown anonymously |

## Project structure

```
start.py                 start script
environment.yml          conda environment
app/
  app.py                 Streamlit app: picks the page from the URL
  page_*.py              the three pages (cohort, group, student)
  core.py                risk, CIU, what-if, goal map, comparison (no UI)
  charts.py              Plotly charts
  wording.py             turns CIU numbers into sentences
  ui.py                  small shared Streamlit helpers
  train.py               trains and saves the models to models/
  texts.toml             all texts shown in the app
src/                     shared code: training, CIU helpers, coalitions, codebook
documentation/           decisions, findings and the frontend plan
*.ipynb                  notebooks from the analysis phase
```