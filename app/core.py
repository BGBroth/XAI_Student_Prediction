"""Everything the app computes: risk, CIU explanations, what-if and the 1st-semester goal map.
No plotting and no UI text here.
"""
from itertools import combinations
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
FIRST_CHOICE = 1                           # 'Application order' of a first-choice course (1..6 in the data)
INTERVENTION_TARGETS = {                   # helpful target value for each actionable lever
    'Tuition fees up to date': 1,
    'Debtor': 0,
    'Scholarship holder': 1,
    'Application order': FIRST_CHOICE,
}
RISK_RANK = {'high': 0, 'medium': 1, 'low': 2}

SEM1 = {k: f'Curricular units 1st sem ({k})'
        for k in ['credited', 'enrolled', 'evaluations', 'approved', 'grade', 'without evaluations']}
MIN_GROUP = 15                             # fewer test students than this: too few to judge a group's reliability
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
        # CIU per test student and area (student x area), for finding similar students quickly
        self.cohort_ci = self.cohort_ciu.pivot(index='student', columns='concept', values='CI')
        self.cohort_cu = self.cohort_ciu.pivot(index='student', columns='concept', values='CU')
        self._cache = {}

    # ---- students and risk -------------------------------------------------

    def student(self, i):
        return self.raw_test_1b.iloc[i].copy()

    def score(self, row):
        """Model score for staying (0..1)"""
        X = apply_onehot(row.to_frame().T, self.encoder_1b)[self.columns_1b]
        return float(A.staying_score(self.model_1b, X)[0])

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
        """CIU of each feature inside one area. CI_rel = share of the area's influence."""
        res = K.drill_down(self.ciu, row, COALITIONS, area)
        return res[['raw_feature', 'label', 'value', 'CI', 'CU', 'Cinfl', 'CI_rel', 'ymin', 'ymax']]

    def traverse(self, row, feature, n=60):
        """Score for every possible value of one feature, everything else kept as it is."""
        if feature in self.ciu.category_mapping:
            xs = np.array(self.ciu.category_mapping[feature], dtype=float)
        else:
            data = self.raw_train_1b[feature]
            xs = np.linspace(data.quantile(0.01), data.quantile(0.99), n)
            xs = np.unique(np.append(xs, float(row[feature])))   # include the student's own value
        grid = pd.DataFrame([row] * len(xs)).astype(float)
        grid[feature] = xs
        return pd.DataFrame({
            'value': xs,
            'label': [A.decode(feature, x) for x in xs],
            'score': self.ciu.predictor(grid)[:, 0],
            'is_student': np.isclose(xs, float(row[feature])),
        })

    def compare(self, row_a, row_b, area=None):
        """Contrastive CIU"""
        if area is None:
            a, b = self.coalition_ciu(row_a), self.coalition_ciu(row_b)
            name = 'area'
        else:
            a, b = self.feature_ciu(row_a, area), self.feature_ciu(row_b, area)
            name = 'raw_feature'
        return pd.DataFrame({name: a[name], 'contrast': contrastive_ciu(a, b), 'CU_a': a.CU, 'CU_b': b.CU})

    # ---- how sure is the model? -----------------------------------------------

    def known_mistakes(self, i, level, n=5):
        """The n test students most similar to student i whose real outcome went the other way:
        same risk level, but dropped out (low risk) or stayed (medium and high risk).
        Similar = flattest contrastive CIU chart: D(a, b) = sum over areas k of (CI_a,k * (CU_a,k - CU_b,k))^2.
        Returns D per student, smallest first."""
        c = self.cohort
        pool = c.index[(c.risk == level) & (c.dropped_out == (level == 'low')) & (c.index != i)]
        ci, cu = self.cohort_ci.loc[i], self.cohort_cu.loc[i]
        d = ((cu - self.cohort_cu.loc[pool]) * ci).pow(2).sum(axis=1)
        return d.nsmallest(n)

    def group_reliability(self, i, level):
        """How often test students of the same risk level and with the same main driver (main strength
        for low risk, main problem otherwise) really dropped out. None if the group is too small."""
        key = 'main_strength' if level == 'low' else 'main_problem'
        driver = self.cohort.at[i, key]
        if pd.isna(driver):
            return None
        g = self.cohort[(self.cohort.risk == level) & (self.cohort[key] == driver)]
        if len(g) < MIN_GROUP:
            return None
        return {'driver': driver, 'n': len(g), 'dropout_rate': float(g.dropped_out.mean())}

    # ---- what-if -------------------------------------------------------------

    @staticmethod
    def with_changes(row, changes):
        """Copy of the student with some values changed, e.g. {'Debtor': 0}."""
        new = row.copy()
        for f, v in changes.items():
            new[f] = v
        return new

    def best_interventions(self, row):
        """Search all combinations of actionable support levers (counterfactual recourse).
        Returns the minimal combination that improves the risk band (if any) and the best overall."""
        cur_score = self.score(row)
        cur_level = str(A.risk_level(cur_score))
        cur_rank = RISK_RANK[cur_level]

        # Only consider levers that are not already at their helpful target value
        levers = [f for f, target in INTERVENTION_TARGETS.items() if float(row[f]) != float(target)]
        if not levers:
            return {
                'current_score': cur_score, 'current_level': cur_level,
                'available': [], 'improves_band': None, 'reaches_low': None, 'best_overall': None,
            }

        subsets = [list(combo) for r in range(1, len(levers) + 1) for combo in combinations(levers, r)]
        rows = [self.with_changes(row, {f: INTERVENTION_TARGETS[f] for f in sub}) for sub in subsets]
        X = apply_onehot(pd.DataFrame(rows), self.encoder_1b)[self.columns_1b]
        scores = A.staying_score(self.model_1b, X)

        candidates = []
        for sub, sc in zip(subsets, scores):
            lvl = str(A.risk_level(sc))
            candidates.append({
                'actions': sub,
                'changes': {f: INTERVENTION_TARGETS[f] for f in sub},
                'score': float(sc),
                'delta': float(sc - cur_score),
                'level': lvl,
                'rank': RISK_RANK[lvl],
            })

        # Best combination that reaches a strictly better risk band (highest band, then fewest actions, then highest score)
        better_band = [c for c in candidates if c['rank'] > cur_rank]
        improves_band = (min(better_band, key=lambda c: (-c['rank'], len(c['actions']), -c['score']))
                         if better_band else None)

        # Minimal combination that reaches Low risk
        low_cands = [c for c in candidates if c['level'] == 'low']
        reaches_low = (min(low_cands, key=lambda c: (len(c['actions']), -c['score']))
                       if low_cands else None)

        # Best overall score improvement (prefer fewer actions on near-ties within 0.01)
        best_sc = max(c['score'] for c in candidates)
        near_best = [c for c in candidates if c['score'] >= best_sc - 0.01]
        best_overall = min(near_best, key=lambda c: (len(c['actions']), -c['score']))
        if best_overall['delta'] < 0.015:
            best_overall = None

        return {
            'current_score': cur_score, 'current_level': cur_level,
            'available': levers, 'improves_band': improves_band,
            'reaches_low': reaches_low, 'best_overall': best_overall,
        }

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

    def sem1_check(self, row, approved, grade, enrolled=None):
        """Stage 2 risk dict for a single 1st-semester plan (subjects passed, average grade)."""
        course = self.courses[int(row['Course'])]
        enrolled = enrolled or course['enrolled']
        plan = pd.DataFrame([sem1_row(row, course, enrolled, int(approved), float(grade))])[self.raw_train_s2.columns]
        score = float(self.score_s2(plan)[0])
        return self.risk(score, stage='2')

    @staticmethod
    def sem1_targets(grid):
        """Pareto-minimal (subjects_passed, min_grade) thresholds for reaching medium / low risk."""
        if not grid.get('available'):
            return {'available': False}
        scores, approved, grades, enrolled = grid['scores'], grid['approved'], grid['grades'], grid['enrolled']
        zone = np.digitize(scores, A.STAY_BANDS[1:-1])   # 0 high, 1 medium, 2 low
        out = {'available': True, 'enrolled': int(enrolled)}
        for target_name, target_zone in [('medium', 1), ('low', 2)]:
            pairs = []
            best_grade_so_far = float('inf')
            for j, a in enumerate(approved):
                hits = np.where(zone[:, j] >= target_zone)[0]
                if len(hits):
                    g = float(grades[hits[0]])
                    # Keep only if passing more subjects actually lowers the required grade
                    if g < best_grade_so_far:
                        pairs.append((int(a), g))
                        best_grade_so_far = g
            out[target_name] = pairs
        return out

    def similar_peers(self, row, k=8):
        """The k most similar earlier students of the same course who stayed, and how they did."""
        stayed = (self.y_train == 0) & (self.raw_train_s2[SEM1['enrolled']].to_numpy() > 0)
        same = stayed & (self.raw_train_1b['Course'].to_numpy() == row['Course'])
        similar_risk = same & (np.abs(self.scores_train_1b - self.score(row)) <= 0.25)
        if similar_risk.sum() >= k:
            pool, same_course = similar_risk, True
        elif same.sum() >= 5:
            pool, same_course = same, True
        else:
            pool, same_course = stayed, False

        X = self.raw_train_1b.loc[pool, PEER_FEATURES].astype(float)
        mean, std = X.mean(), X.std().replace(0, 1)
        dist = (((X - mean) / std - (row[PEER_FEATURES].astype(float) - mean) / std) ** 2).sum(axis=1)
        peers = self.raw_train_s2.loc[dist.nsmallest(k).index]
        return {'n': len(peers),
                'same_course': same_course,
                'pool_size': int(pool.sum()),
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
