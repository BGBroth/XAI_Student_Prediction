"""Train both models once and save everything the app needs to models/advisor.joblib.

Run from the repository root:  python app/train.py   (takes a few minutes)

Saved:
  - Stage 1B model (new students) and Stage 2 model (after the 1st semester), with their encoders
  - the original (not one-hot) rows of all students, train and test
  - the staying score of every new student (test set)
  - coalition CIU for every new student and their main problem / main strength
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd

from src import advisor as A
from src import ciu_coalitions as K
from src import ciu_explain as C
from src.train_stages import get_stage_model_and_testset

BUNDLE_PATH = ROOT / 'models' / 'advisor.joblib'
SEED = 42


def build_ciu(model, raw_train, encoder):
    """CIU over the original features. Coalitions only use value combinations of real students."""
    return K.make_ciu(model, raw_train, encoder, mode='observed', max_samples=4000)


def cohort_ciu(ciu, raw_test):
    """Coalition CIU for every student: one row per student and coalition."""
    parts = []
    for student, row in raw_test.iterrows():
        res = K.explain_coalitions(ciu, row, K.ADVISOR_APP)
        res['student'] = student
        parts.append(res[['student', 'concept', 'CI', 'CU', 'Cinfl', 'ymin', 'ymax']])
    return pd.concat(parts, ignore_index=True)


def main_areas(ciu_long):
    """Per student: the coalition that pulls the score down most (main problem) and up most (main
    strength), measured by CIU's contextual influence. None if no coalition pulls in that direction."""
    infl = ciu_long.pivot(index='student', columns='concept', values='Cinfl')
    return pd.DataFrame({
        'main_problem': infl.idxmin(axis=1).where(infl.min(axis=1) < 0),
        'main_strength': infl.idxmax(axis=1).where(infl.max(axis=1) > 0),
    })


def main():
    print('Training Stage 1B (new students) ...')
    model_1b, X_train_1b, X_test_1b, y_train, y_test, enc_1b = get_stage_model_and_testset(
        '1b', seed=SEED, return_encoder=True)
    print('Training Stage 2 (after 1st semester) ...')
    model_s2, X_train_s2, X_test_s2, _, _, enc_s2 = get_stage_model_and_testset(
        '2', seed=SEED, return_encoder=True)

    # Students are numbered 0..n-1 in the order of the test set (same numbers as in the notebooks)
    raw_test_1b = C.raw_stage_rows(X_test_1b, '1b').reset_index(drop=True)
    raw_train_1b = C.raw_stage_rows(X_train_1b, '1b')

    print(f'Computing CIU for {len(raw_test_1b)} new students ...')
    ciu = build_ciu(model_1b, raw_train_1b, enc_1b)
    ciu_long = cohort_ciu(ciu, raw_test_1b)

    cohort = main_areas(ciu_long)
    cohort['score'] = A.staying_score(model_1b, X_test_1b)
    cohort['risk'] = [str(A.risk_level(s)) for s in cohort.score]
    cohort['dropped_out'] = y_test.to_numpy()  # real outcome, only for validation

    BUNDLE_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({
        'model_1b': model_1b, 'encoder_1b': enc_1b, 'columns_1b': list(X_train_1b.columns),
        'model_s2': model_s2, 'encoder_s2': enc_s2, 'columns_s2': list(X_train_s2.columns),
        'raw_train_1b': raw_train_1b,
        'raw_test_1b': raw_test_1b,
        'raw_train_s2': C.raw_stage_rows(X_train_s2, '2'),
        'raw_test_s2': C.raw_stage_rows(X_test_s2, '2').reset_index(drop=True),
        'y_train': y_train.to_numpy(),
        'scores_train_1b': A.staying_score(model_1b, X_train_1b),
        'scores_test_s2': A.staying_score(model_s2, X_test_s2),
        'cohort': cohort,
        'cohort_ciu': ciu_long,
    }, BUNDLE_PATH, compress=3)
    print(f'Saved to {BUNDLE_PATH}')
    print(pd.crosstab(cohort.main_problem.fillna('none'), cohort.risk))


if __name__ == '__main__':
    main()
