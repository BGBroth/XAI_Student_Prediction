"""Everything the app computes: risk, SHAP and CIU explanations, what-if and the 1st-semester goal map.
No plotting and no UI text here.
"""
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(APP_DIR.parent), str(APP_DIR)]   # find src/ and train.py from anywhere

import joblib
import numpy as np
import pandas as pd
from ciu.CIU import contrastive_ciu

from src import advisor as A
from src import ciu_coalitions as K
from src.train_stages import apply_onehot
from train import BUNDLE_PATH, build_ciu

COALITIONS = K.ADVISOR_APP                 # {name: [features]}
ACTIONABLE = K.ADVISOR_APP_ACTIONABLE      # ['Money', 'Course choice']
HIDDEN = K.ADVISOR_APP_HIDDEN              # areas whose features are not shown one by one (none for now)
MONEY_FEATURES = ['Tuition fees up to date', 'Debtor', 'Scholarship holder']
FIRST_CHOICE = 1                           # Existing switch code for 'Application order'

SEM1 = {k: f'Curricular units 1st sem ({k})'
        for k in ['credited', 'enrolled', 'evaluations', 'approved', 'grade', 'without evaluations']}
SIMILAR_FEATURES = ['Age at enrollment', 'Admission grade', 'Previous qualification (grade)']
PEER_FEATURES = ['Age at enrollment', 'Admission grade', 'Previous qualification (grade)',
                 'Tuition fees up to date', 'Debtor', 'Scholarship holder', 'Daytime/evening attendance']


class Advisor:
    def __init__(self):
        b = joblib.load(BUNDLE_PATH)
        self.__dict__.update(b)            # model_1b, raw_test_1b, cohort, ... (see train.py)
        self.ciu = build_ciu(self.model_1b, self.raw_train_1b, self.encoder_1b)
        self.bands_1b = band_stats(self.cohort.score, self.cohort.dropped_out)
        self.bands_s2 = band_stats(self.scores_test_s2, self.cohort.dropped_out)
        self.courses = course_profiles(self.raw_train_s2)
        self._cache = {}
        self._shap_cache = {}
        self._single_scores = {}

    # ---- students and risk -------------------------------------------------

    def student(self, i):
        return self.raw_test_1b.iloc[i].copy()

    def _encode_1b(self, row):
        return apply_onehot(row.to_frame().T, self.encoder_1b)[self.columns_1b]

    def score(self, row):
        """Model score for staying (0..1)"""
        return float(A.staying_score(self.model_1b, self._encode_1b(row))[0])

    def recorded_shap(self, i):
        """Class 0 reference and signed contributions for a recorded test position."""
        return self._profile_shap(self.student(i))

    def _profile_shap(self, row):
        # The recorded row and all its scenarios share the same test index.
        key = (row.name, tuple(row.items()))
        if key not in self._shap_cache:
            X = self._encode_1b(row)
            explanation = A.shap_values(self.model_1b, X, outcome='stay')
            terms = A.per_original_feature(explanation, self.encoder_1b.feature_names_in_).iloc[0]
            self._shap_cache[key] = float(explanation.base_values[0]), terms
        reference, terms = self._shap_cache[key]
        return reference, terms.copy()

    def risk(self, score, stage='1b'):
        """Risk level and how students in that level did historically."""
        level = str(A.risk_level(score))
        return {'level': level, 'score': score, **(self.bands_1b if stage == '1b' else self.bands_s2)[level]}

    def group(self, level):
        """Students of one risk level, highest risk first."""
        return self.cohort[self.cohort.risk == level].sort_values('score')

    # ---- CIU -----------------------------------------------------------------

    def coalition_ciu(self, row):
        """CIU per area (coalition)"""
        key = tuple(row.round(4))
        if key not in self._cache:
            res = K.explain_coalitions(self.ciu, row, COALITIONS)
            res = res.rename(columns={'concept': 'area'})[['area', 'CI', 'CU', 'Cinfl', 'ymin', 'ymax', 'members']]
            res['actionable'] = res.area.isin(ACTIONABLE)
            res['hidden'] = res.area.isin(HIDDEN)
            self._cache[key] = res
        return self._cache[key].copy()

    def feature_ciu(self, row, area):
        """Single-feature CIU. CI_rel compares spans only where the estimated ranges nest."""
        res = K.drill_down(self.ciu, row, COALITIONS, area)
        return res[['raw_feature', 'label', 'value', 'CI', 'CU', 'Cinfl', 'CI_rel', 'ymin', 'ymax']]

    def traverse(self, row, feature, n=60):
        """Scores over a one-feature grid, including the recorded value even for unseen codes."""
        if feature in self.ciu.category_mapping:
            xs = np.array(self.ciu.category_mapping[feature], dtype=float)
        else:
            data = self.raw_train_1b[feature]
            xs = np.linspace(data.quantile(0.01), data.quantile(0.99), n)
        xs = np.unique(np.append(xs, float(row[feature])))
        grid = pd.DataFrame([row] * len(xs)).astype(float)
        grid[feature] = xs
        return pd.DataFrame({
            'value': xs,
            'label': [A.decode(feature, x) for x in xs],
            'score': self.ciu.predictor(grid)[:, 0],
            'is_student': xs == float(row[feature]),
        })

    def compare(self, row_a, row_b, area=None):
        """CI(A) times the difference in relative positions. A flat range has no position."""
        if area is None:
            a, b = self.coalition_ciu(row_a), self.coalition_ciu(row_b)
            name = 'area'
        else:
            a, b = self.feature_ciu(row_a, area), self.feature_ciu(row_b, area)
            name = 'raw_feature'
        contrast = contrastive_ciu(a, b).where((a.CI > 0) & (b.CI > 0))
        return pd.DataFrame({name: a[name], 'contrast': contrast, 'CU_a': a.CU, 'CU_b': b.CU})

    def similar_students(self, row, level):
        """New students of one risk level, most similar first. Similar = close in what cannot be
        changed (age, grades, same course)"""
        g = self.raw_test_1b.loc[self.group(level).index]
        g = g.drop(row.name, errors='ignore')                           # not the student itself
        std = self.raw_train_1b[SIMILAR_FEATURES].std()
        dist = (((g[SIMILAR_FEATURES] - row[SIMILAR_FEATURES]) / std) ** 2).sum(axis=1)
        dist += 2 * (g['Course'] != row['Course'])                      # same course counts a lot
        return dist.sort_values().index

    # ---- what-if -------------------------------------------------------------

    @staticmethod
    def with_changes(row, changes):
        """Copy of the student with some values changed, e.g. {'Debtor': 0}."""
        new = row.copy()
        for f, v in changes.items():
            new[f] = v
        return new

    def scenario_breakdown(self, row, alternative, edited, before, after):
        """Matched Stage 1B attributions and direct single-switch tests from the original."""
        base, original = self._profile_shap(row)
        other_base, changed = self._profile_shap(alternative)
        shifts = changed - original
        # Keep the direct prediction available even if an explanation cannot be reconciled.
        if not np.allclose([base, base + original.sum(), shifts.sum()],
                           [other_base, before, after - before], rtol=0, atol=1e-7):
            return None
        singles = {}
        if len(edited) > 1:
            for f in edited:
                key = (row.name, f, alternative[f])
                if key not in self._single_scores:
                    self._single_scores[key] = self.score(self.with_changes(row, {f: alternative[f]}))
                singles[f] = self._single_scores[key] - before
        return pd.DataFrame({'recorded': original, 'scenario': changed, 'shift': shifts}), singles

    # ---- 1st semester goal map (Stage 2 model) ---------------------------------

    def score_s2(self, rows):
        X = apply_onehot(rows, self.encoder_s2)[self.columns_s2]
        return A.staying_score(self.model_s2, X)

    def sem1_grid(self, row, enrolled=None):
        """Stage 2 score for every plan (subjects passed x average grade) in the student's course."""
        course = self.courses[int(row['Course'])]
        if not course['has_data']:
            return {'available': False}
        enrolled = enrolled or course['enrolled']
        approved = np.arange(1, enrolled + 1)
        grades = np.arange(10.0, course['grade_max'] + 0.01, 0.5)
        plans = [sem1_row(row, course, enrolled, a, g) for g in grades for a in approved]
        scores = self.score_s2(pd.DataFrame(plans)[self.raw_train_s2.columns])
        return {'available': True, 'enrolled': enrolled, 'approved': approved, 'grades': grades,
                'scores': scores.reshape(len(grades), len(approved))}

    def similar_peers(self, row, k=8):
        """The k most similar earlier students of the same course who stayed, and how they did."""
        stayed = (self.y_train == 0) & (self.raw_train_s2[SEM1['enrolled']].to_numpy() > 0)
        same = stayed & (self.raw_train_1b['Course'].to_numpy() == row['Course'])
        similar_risk = same & (np.abs(self.scores_train_1b - self.score(row)) <= 0.25)
        pool = similar_risk if similar_risk.sum() >= k else same if same.sum() >= 5 else stayed

        X = self.raw_train_1b.loc[pool, PEER_FEATURES].astype(float)
        mean, std = X.mean(), X.std().replace(0, 1)
        dist = (((X - mean) / std - (row[PEER_FEATURES].astype(float) - mean) / std) ** 2).sum(axis=1)
        peers = self.raw_train_s2.loc[dist.nsmallest(k).index]
        return {'n': len(peers),
                'approved': float(peers[SEM1['approved']].median()),
                'grade': float(peers.loc[peers[SEM1['grade']] > 0, SEM1['grade']].median())}


# ---- helpers ---------------------------------------------------------------------

def band_stats(scores, dropped_out):
    """Per risk level: number of students and how many stayed / dropped out historically."""
    levels = pd.cut(np.asarray(scores), A.STAY_BANDS, labels=A.RISK_LEVELS, include_lowest=True)
    df = pd.DataFrame({'level': levels, 'dropped': np.asarray(dropped_out)})
    return {lvl: {'n': int((df.level == lvl).sum()),
                  'dropout_rate': float(df.dropped[df.level == lvl].mean()),
                  'stay_rate': 1 - float(df.dropped[df.level == lvl].mean())}
            for lvl in A.RISK_LEVELS}


def course_profiles(raw_train_s2):
    """Typical 1st-semester numbers per course, learned from earlier students of that course."""
    profiles = {}
    for code, g in raw_train_s2.groupby('Course'):
        nz = g[g[SEM1['enrolled']] > 0]
        has_data = (g[SEM1['enrolled']] == 0).mean() < 0.5 and len(nz) >= 5
        if not has_data:
            profiles[int(code)] = {'has_data': False}
            continue
        grades = nz.loc[nz[SEM1['grade']] > 0, SEM1['grade']]
        enrolled = int(round(nz[SEM1['enrolled']].median()))
        evaluations = {a: int(round(sub[SEM1['evaluations']].median()))
                       for a, sub in nz.groupby(SEM1['approved']) if len(sub) >= 3}
        profiles[int(code)] = {
            'has_data': True,
            'enrolled': enrolled,
            'credited': int(round(nz[SEM1['credited']].median())),
            'without_eval': int(round(nz[SEM1['without evaluations']].median())),
            'grade_max': float(np.clip(np.round(grades.quantile(0.9) * 2) / 2, 13, 18)),
            'evaluations': evaluations,    # typical number of exams for a number of subjects passed
        }
    return profiles


def sem1_row(row, course, enrolled, approved, grade):
    """Stage 2 input: the student's enrollment data plus one 1st-semester plan."""
    d = row.astype(float).to_dict()
    d[SEM1['credited']] = course['credited']
    d[SEM1['enrolled']] = enrolled
    d[SEM1['evaluations']] = max(approved, course['evaluations'].get(approved, enrolled))
    d[SEM1['approved']] = approved
    d[SEM1['grade']] = grade
    d[SEM1['without evaluations']] = course['without_eval']
    return d
