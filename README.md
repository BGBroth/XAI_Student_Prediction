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
| Personal background | no, shown as one area only, details hidden |

For every area: how much it can change the outlook (importance) and how favourable the student's
situation is (utility). Advisors can open an area to see its features and follow one feature across all its values.

## Project structure

```
start.py                 start script
environment.yml          conda environment
app/
  app.py                 Streamlit app
  core.py                risk, CIU, what-if, goal map (no UI)
  train.py               trains and saves the models to models/
  texts.toml             all texts shown in the app
src/                     shared code: training, CIU helpers, coalitions, codebook
documentation/           decisions, findings and the frontend plan
*.ipynb                  notebooks from the analysis phase
```

The build plan for the app is in [documentation/frontend_plan.md](documentation/frontend_plan.md).
