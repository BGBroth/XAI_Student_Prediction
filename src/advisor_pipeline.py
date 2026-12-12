"""Advisor-facing Stage 1B pipeline with forward-looking Semester 1 goal planning.

Architecture:
  1. Screening & Diagnosis (Stage 1B model, 24 enrollment + tuition features):
     - Ranks incoming students into empirical risk bands (HIGH / MEDIUM / LOW).
     - Because the Stage 1B RandomForest uses `class_weight='balanced'`, raw model
       scores are NOT true real-world probabilities. We report risk tiers paired
       with empirical continuation / dropout rates measured on the held-out test set.
     - Explains *why* a student is at risk at two levels of detail:
         * Overview: Coalition CIU (Variant C: "advisor — can we act on it?",
           `mode='observed'`) separating actionable areas from fixed background.
         * Details: Aggregated TreeSHAP (staying direction: green = helps stay,
           red = pushes toward dropout) with decoded labels and actionable hints.
  2. Forward-Looking Action Plan (Stage 2 model, Semester 1 recourse):
     - Holds the student's 24 Stage 1B enrollment features fixed and simulates
       plausible Semester 1 outcomes (`approved` subjects & average `grade` on
       the 0-20 Portuguese scale) using realistic per-course bounds learned from
       the training set.
     - Automatically flags courses with missing/zero Semester 1 records (e.g.,
       Course 171: Animation and Multimedia Design) instead of inventing targets.
     - Enforces strict plausibility invariants (`0 <= approved <= enrolled`,
       `grade == 0` when `approved == 0`, `10 <= grade <= course_p90` when
       `approved >= 1`, realistic course-matched `evaluations >= approved`).
     - Supports recommendations with real peer precedents (similar historical
       students on the same course who continued their studies).
"""
from __future__ import annotations

from dataclasses import dataclass
import html
from typing import Dict, List, Optional, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.colors import ListedColormap
from sklearn.preprocessing import StandardScaler

from . import advisor as A
from . import ciu_coalitions as K
from . import ciu_explain as C
from .train_stages import (
    DEFAULT_ONEHOT_FEATURES,
    SEM1_FEATURES,
    apply_onehot,
    evaluate,
    get_stage_model_and_testset,
)

# ---------------------------------------------------------------------------
# Constants & advisor-friendly labels
# ---------------------------------------------------------------------------

ACTIONABLE_FEATURES = {
    'Tuition fees up to date',
    'Debtor',
    'Scholarship holder',
    'Course',
    'Daytime/evening attendance',
}

FINANCIAL_FEATURES = {'Tuition fees up to date', 'Debtor', 'Scholarship holder'}

# Coalition vocabulary tailored to advising (Variant C from ciu_coalitions)
ADVISOR_COALITIONS = K.VARIANTS['C: advisor (can we act on it?)'][1]

COALITION_DESCRIPTIONS = {
    'Money (advisor can help)': 'Tuition status, debt, and scholarship',
    'Study programme (could switch)': 'Selected course and daytime/evening schedule',
    'Academic record (fixed)': 'Previous degree, prior grades, and application route',
    'Background (fixed)': 'Age, personal circumstances, and family background',
    'Economy (no control)': 'Macroeconomic conditions at enrollment',
}

RISK_META = {
    'high': {
        'label': 'HIGH RISK',
        'short': 'High',
        'color': '#c0392b',
        'bg': '#fdecea',
        'border': '#e6b0aa',
    },
    'medium': {
        'label': 'MEDIUM RISK',
        'short': 'Medium',
        'color': '#b7791f',
        'bg': '#fef9e7',
        'border': '#f5cba7',
    },
    'low': {
        'label': 'LOW RISK',
        'short': 'Low',
        'color': '#1e8449',
        'bg': '#eafaf1',
        'border': '#a9dfbf',
    },
}

PEER_NUMERIC_FEATURES = [
    'Age at enrollment',
    'Admission grade',
    'Previous qualification (grade)',
    'Tuition fees up to date',
    'Debtor',
    'Scholarship holder',
    'Daytime/evening attendance',
    'Gender',
    'Displaced',
]

# Typical benchmark students used across the team's notebooks
BENCHMARK_STUDENTS = {
    9: 'mature student',
    2: 'borderline',
    380: 'money problems, but stayed',
    29: 'clear case of dropout',
    22: 'typical low-risk',
    30: 'missed dropout',
}


@dataclass
class CourseProfile:
    """Realistic Semester 1 academic bounds learned from training students in one course."""

    course_code: int
    course_name: str
    n_train: int
    n_nonzero_enrolled: int
    zero_enrolled_rate: float
    has_sem1_data: bool
    small_sample: bool
    typical_enrolled: int
    min_enrolled: int
    max_enrolled: int
    typical_credited: int
    typical_without_eval: int
    grade_min: float
    grade_max: float
    eval_by_approved: Dict[int, int]


# ---------------------------------------------------------------------------
# Core system
# ---------------------------------------------------------------------------

class AdvisorSystem:
    """End-to-end Stage 1B advisor screening + Stage 2 Semester 1 goal planner."""

    def __init__(self, seed: int = 42, verbose: bool = True):
        self.seed = seed

        # 1. Train Stage 1B (enrollment screening) and Stage 2 (Semester 1 simulator)
        #    Both share the exact same stratified 80/20 split (RANDOM_STATE=42).
        (
            self.model_1b,
            self.X_train_1b,
            self.X_test_1b,
            self.y_train,
            self.y_test,
            self.encoder_1b,
        ) = get_stage_model_and_testset('1b', seed=seed, verbose=verbose, return_encoder=True)

        (
            self.model_s2,
            self.X_train_s2,
            self.X_test_s2,
            _,
            _,
            self.encoder_s2,
        ) = get_stage_model_and_testset('2', seed=seed, verbose=verbose, return_encoder=True)

        # Raw (unencoded) feature frames aligned with train/test indices
        self.R_train_1b = C.raw_stage_rows(self.X_train_1b, '1b')
        self.R_test_1b = C.raw_stage_rows(self.X_test_1b, '1b')
        self.R_train_s2 = C.raw_stage_rows(self.X_train_s2, '2')
        self.R_test_s2 = C.raw_stage_rows(self.X_test_s2, '2')

        # 2. Precompute Stage 1B scores & empirical risk-band tables (Option 1b)
        self.scores_train_1b = A.staying_score(self.model_1b, self.X_train_1b)
        self.scores_test_1b = A.staying_score(self.model_1b, self.X_test_1b)
        self.scores_test_s2 = A.staying_score(self.model_s2, self.X_test_s2)

        self.band_stats_1b = self._compute_band_stats(self.scores_test_1b, self.y_test)
        self.band_stats_s2 = self._compute_band_stats(self.scores_test_s2, self.y_test)

        # 3. Precompute Stage 1B SHAP explainer & test-set SHAP values for instant lookup
        self.shap_explainer_1b = shap.TreeExplainer(self.model_1b)
        self._stay_idx_1b = list(self.model_1b.classes_).index(A.OUTCOMES['stay'])
        self._stay_idx_s2 = list(self.model_s2.classes_).index(A.OUTCOMES['stay'])

        sv_all = self.shap_explainer_1b(self.X_test_1b)[:, :, self._stay_idx_1b]
        self.shap_test_1b = sv_all
        self.shap_test_orig = A.per_original_feature(sv_all)
        self.shap_test_orig.index = self.R_test_1b.index

        # 4. Coalition CIU (Variant C, observed realistic combinations only)
        self.ciu_coal = K.make_ciu(
            self.model_1b, self.R_train_1b, self.encoder_1b, mode='observed', max_samples=4000
        )
        self._coalition_cache: Dict[Tuple, pd.DataFrame] = {}

        # 5. Per-course Semester 1 profiles (learned strictly from training data)
        self.course_profiles: Dict[int, CourseProfile] = self._build_course_profiles()

        # 6. Pre-fit peer similarity scaler on training students who continued (y_train == 0)
        self._peer_scaler = StandardScaler().fit(self.R_train_1b[PEER_NUMERIC_FEATURES].astype(float))
        self._peer_train_matrix = self._peer_scaler.transform(
            self.R_train_1b[PEER_NUMERIC_FEATURES].astype(float)
        )

    # ------------------------------------------------------------------
    # Encoding & scoring helpers
    # ------------------------------------------------------------------

    def _as_df(self, raw_1b: pd.Series | pd.DataFrame) -> pd.DataFrame:
        if isinstance(raw_1b, pd.Series):
            return raw_1b.to_frame().T.copy()
        return raw_1b.copy()

    def encode_1b(self, raw_1b: pd.DataFrame) -> pd.DataFrame:
        return apply_onehot(raw_1b[self.R_train_1b.columns], self.encoder_1b)[self.X_train_1b.columns]

    def encode_s2(self, raw_s2: pd.DataFrame) -> pd.DataFrame:
        return apply_onehot(raw_s2[self.R_train_s2.columns], self.encoder_s2)[self.X_train_s2.columns]

    def staying_score_1b(self, raw_1b: pd.Series | pd.DataFrame) -> float:
        X = self.encode_1b(self._as_df(raw_1b))
        return float(self.model_1b.predict_proba(X)[0, self._stay_idx_1b])

    def staying_scores_s2(self, raw_s2_df: pd.DataFrame) -> np.ndarray:
        X = self.encode_s2(raw_s2_df)
        return self.model_s2.predict_proba(X)[:, self._stay_idx_s2]

    # ------------------------------------------------------------------
    # Empirical risk bands (Option 1b)
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_band_stats(scores: np.ndarray, y_true: pd.Series) -> Dict[str, dict]:
        bands = pd.cut(scores, A.STAY_BANDS, labels=A.RISK_LEVELS, include_lowest=True)
        df = pd.DataFrame({'level': bands, 'dropped': np.asarray(y_true, dtype=int)})
        stats: Dict[str, dict] = {}
        for lvl, lo, hi in zip(A.RISK_LEVELS, A.STAY_BANDS, A.STAY_BANDS[1:]):
            sub = df[df['level'] == lvl]
            n = int(len(sub))
            drop_rate = float(sub['dropped'].mean()) if n > 0 else np.nan
            stay_rate = 1.0 - drop_rate if n > 0 else np.nan
            stats[lvl] = {
                'level': lvl,
                'n': n,
                'dropout_rate': drop_rate,
                'stay_rate': stay_rate,
                'score_lo': lo,
                'score_hi': hi,
            }
        return stats

    def band_info(self, score: float, stage: str = '1b') -> dict:
        """Return risk level and empirical historical outcome rates for a score."""
        lvl = str(A.risk_level(score))
        stats = self.band_stats_1b if stage == '1b' else self.band_stats_s2
        info = dict(stats[lvl])
        info['score'] = float(score)
        info['meta'] = RISK_META[lvl]
        return info

    def empirical_risk_table(self, stage: str = '1b') -> pd.DataFrame:
        """Advisor-readable table translating each risk level into real historical outcomes."""
        stats = self.band_stats_1b if stage == '1b' else self.band_stats_s2
        rows = []
        for lvl in A.RISK_LEVELS:
            s = stats[lvl]
            rows.append({
                'Risk Group': RISK_META[lvl]['label'],
                'Students in Test Cohort': s['n'],
                'Historically Continued': f"{s['stay_rate']:.0%}" if s['n'] else 'n/a',
                'Historically Dropped Out': f"{s['dropout_rate']:.0%}" if s['n'] else 'n/a',
            })
        return pd.DataFrame(rows)

    def metrics_summary(self) -> pd.DataFrame:
        """Compact technical validation table (for project evaluation section)."""
        return pd.DataFrame({
            'Stage 1B (Enrollment + Tuition)': evaluate(self.model_1b, self.X_test_1b, self.y_test),
            'Stage 2 (After 1st Semester)': evaluate(self.model_s2, self.X_test_s2, self.y_test),
        }).round(3)

    # ------------------------------------------------------------------
    # Per-course Semester 1 profiles (Point 4 & 5)
    # ------------------------------------------------------------------

    def _build_course_profiles(self) -> Dict[int, CourseProfile]:
        df = self.R_train_s2
        profiles: Dict[int, CourseProfile] = {}
        enr_col = 'Curricular units 1st sem (enrolled)'
        app_col = 'Curricular units 1st sem (approved)'
        grd_col = 'Curricular units 1st sem (grade)'
        evl_col = 'Curricular units 1st sem (evaluations)'
        crd_col = 'Curricular units 1st sem (credited)'
        wo_col = 'Curricular units 1st sem (without evaluations)'

        for code, grp in df.groupby('Course'):
            code_int = int(code)
            n_total = int(len(grp))
            nz = grp[grp[enr_col] > 0]
            n_nz = int(len(nz))
            zero_rate = float((grp[enr_col] == 0).mean())
            has_data = (zero_rate < 0.50) and (n_nz >= 5)
            small_sample = has_data and (n_nz < 15)

            if has_data:
                typ_enr = int(round(float(nz[enr_col].median())))
                min_enr = max(1, int(round(float(nz[enr_col].quantile(0.10)))))
                max_enr = max(typ_enr, int(round(float(nz[enr_col].quantile(0.90)))))
                typ_crd = int(round(float(nz[crd_col].median())))
                typ_wo = int(round(float(nz[wo_col].median())))

                nz_grades = nz.loc[nz[grd_col] > 0, grd_col]
                if len(nz_grades) >= 5:
                    g_max = float(np.clip(np.round(nz_grades.quantile(0.90) * 2) / 2, 13.0, 18.0))
                else:
                    g_max = 15.5
                g_min = 10.0  # Portuguese university passing grade threshold

                eval_map: Dict[int, int] = {}
                for ap in range(0, max_enr + 1):
                    sub_ap = nz[nz[app_col] == ap]
                    if len(sub_ap) >= 3:
                        eval_map[ap] = max(ap, int(round(float(sub_ap[evl_col].median()))))
                    else:
                        eval_map[ap] = max(ap, typ_enr)
            else:
                typ_enr = min_enr = max_enr = typ_crd = typ_wo = 0
                g_min, g_max = 10.0, 15.0
                eval_map = {}

            profiles[code_int] = CourseProfile(
                course_code=code_int,
                course_name=A.decode('Course', code_int, max_len=60),
                n_train=n_total,
                n_nonzero_enrolled=n_nz,
                zero_enrolled_rate=zero_rate,
                has_sem1_data=has_data,
                small_sample=small_sample,
                typical_enrolled=typ_enr,
                min_enrolled=min_enr,
                max_enrolled=max_enr,
                typical_credited=typ_crd,
                typical_without_eval=typ_wo,
                grade_min=g_min,
                grade_max=g_max,
                eval_by_approved=eval_map,
            )
        return profiles

    def course_profile(self, course_code: int | float) -> CourseProfile:
        return self.course_profiles[int(round(float(course_code)))]

    # ------------------------------------------------------------------
    # Section 1: Cohort Triage
    # ------------------------------------------------------------------

    def triage_table(
        self,
        risk_filter: str = 'all',
        course_filter: Optional[int] = None,
        financial_only: bool = False,
    ) -> pd.DataFrame:
        """Prioritized table of incoming students sorted from highest to lowest risk."""
        rows = []
        for pos in range(len(self.R_test_1b)):
            raw = self.R_test_1b.iloc[pos]
            score = float(self.scores_test_1b[pos])
            lvl = str(A.risk_level(score))
            course_code = int(raw['Course'])
            has_fin_issue = (int(raw['Tuition fees up to date']) == 0) or (int(raw['Debtor']) == 1)

            if risk_filter != 'all' and lvl != risk_filter:
                continue
            if course_filter is not None and course_code != int(course_filter):
                continue
            if financial_only and not has_fin_issue:
                continue

            sv = self.shap_test_orig.iloc[pos]
            neg = sv[sv < -0.005].sort_values()
            pos_sv = sv[sv > 0.005].sort_values(ascending=False)

            top_risk = (
                f"{A.label(neg.index[0])}: {A.decode(neg.index[0], raw[neg.index[0]], max_len=24)}"
                if len(neg)
                else 'None notable'
            )
            top_help = (
                f"{A.label(pos_sv.index[0])}: {A.decode(pos_sv.index[0], raw[pos_sv.index[0]], max_len=24)}"
                if len(pos_sv)
                else 'None notable'
            )

            rows.append({
                'Student #': pos,
                'Tag': BENCHMARK_STUDENTS.get(pos, ''),
                'Course': A.decode('Course', course_code, max_len=34),
                'Risk Level': RISK_META[lvl]['label'],
                'Financial Flag': 'Yes' if has_fin_issue else 'No',
                'Main Risk Driver': top_risk,
                'Main Protective Factor': top_help,
                '_sort_score': score,
            })

        out = pd.DataFrame(rows)
        if len(out):
            out = out.sort_values('_sort_score', ascending=True).drop(columns='_sort_score').reset_index(drop=True)
        return out

    # ------------------------------------------------------------------
    # Section 2: Student Diagnosis (Aggregated SHAP + Coalition CIU)
    # ------------------------------------------------------------------

    def explain_factors(
        self, raw_1b: pd.Series | pd.DataFrame, student_pos: Optional[int] = None
    ) -> pd.DataFrame:
        """Per-original-feature SHAP contributions (positive = helps stay, negative = risk)."""
        df_row = self._as_df(raw_1b)
        row = df_row.iloc[0]

        if student_pos is not None:
            sv_series = self.shap_test_orig.iloc[student_pos]
        else:
            X_enc = self.encode_1b(df_row)
            expl = self.shap_explainer_1b(X_enc)[:, :, self._stay_idx_1b]
            sv_series = A.per_original_feature(expl).iloc[0]

        records = []
        for feat, val in sv_series.items():
            raw_val = row[feat]
            decoded = A.decode(feat, raw_val, max_len=40)
            note = ''
            # Option 2: neutral check note if parent occupation == 0 ('Student')
            if feat in ("Mother's occupation", "Father's occupation") and int(round(float(raw_val))) == 0:
                note = 'unusual form entry — worth double-checking'

            action_hint = A.ADVISOR_ACTIONS.get(feat, '') if val < 0 else ''
            records.append({
                'feature': feat,
                'label': A.label(feat),
                'raw_value': raw_val,
                'value': decoded,
                'impact': float(val),
                'abs_impact': abs(float(val)),
                'direction': 'helps' if val >= 0 else 'risk',
                'actionable': feat in ACTIONABLE_FEATURES,
                'action_hint': action_hint,
                'note': note,
            })

        return pd.DataFrame(records).sort_values('abs_impact', ascending=False).reset_index(drop=True)

    def explain_coalitions(self, raw_1b: pd.Series | pd.DataFrame) -> pd.DataFrame:
        """Coalition CIU (Variant C, observed combinations only), cached per raw feature tuple."""
        df_row = self._as_df(raw_1b)[self.R_train_1b.columns]
        key = tuple(np.round(df_row.iloc[0].to_numpy(dtype=float), 4))
        if key not in self._coalition_cache:
            res = K.explain_coalitions(self.ciu_coal, df_row.iloc[0], ADVISOR_COALITIONS, seed=0)
            self._coalition_cache[key] = res
        return self._coalition_cache[key].copy()

    def drill_down_coalition(self, raw_1b: pd.Series | pd.DataFrame, concept: str) -> pd.DataFrame:
        df_row = self._as_df(raw_1b)[self.R_train_1b.columns]
        coal_res = self.explain_coalitions(df_row)
        return K.drill_down(self.ciu_coal, df_row.iloc[0], ADVISOR_COALITIONS, concept, concept_res=coal_res, seed=0)

    # ------------------------------------------------------------------
    # Section 3: Semester 1 Constrained Goal Simulator (Stage 2 Recourse)
    # ------------------------------------------------------------------

    def _build_s2_row(
        self,
        raw_1b: pd.Series,
        profile: CourseProfile,
        enrolled: int,
        approved: int,
        grade: float,
        fix_finances: bool = False,
    ) -> dict:
        """Construct one plausible Stage 2 input dict respecting all academic invariants."""
        d = {
            c: (int(round(float(raw_1b[c]))) if c in DEFAULT_ONEHOT_FEATURES else float(raw_1b[c]))
            for c in self.R_train_1b.columns
        }
        if fix_finances:
            d['Tuition fees up to date'] = 1.0
            d['Debtor'] = 0.0

        enrolled = max(1, int(enrolled))
        approved = int(np.clip(approved, 0, enrolled))
        if approved == 0:
            grade_clean = 0.0
        else:
            grade_clean = float(np.clip(grade, 10.0, 20.0))

        # Realistic course-matched evaluation count (>= approved)
        evl = profile.eval_by_approved.get(approved, max(approved, enrolled))
        evl = max(approved, int(evl))

        d['Curricular units 1st sem (credited)'] = float(profile.typical_credited)
        d['Curricular units 1st sem (enrolled)'] = float(enrolled)
        d['Curricular units 1st sem (evaluations)'] = float(evl)
        d['Curricular units 1st sem (approved)'] = float(approved)
        d['Curricular units 1st sem (grade)'] = float(grade_clean)
        d['Curricular units 1st sem (without evaluations)'] = float(profile.typical_without_eval)
        return d

    def simulate_sem1_grid(
        self,
        raw_1b: pd.Series | pd.DataFrame,
        enrolled: Optional[int] = None,
        fix_finances: bool = False,
        grade_step: float = 0.5,
    ) -> dict:
        """Evaluate Stage 2 risk across all plausible (approved subjects, average grade) pairs.

        Returns a dict containing:
          - has_sem1_data: bool (False for anomalous courses like Course 171)
          - profile: CourseProfile
          - enrolled: int
          - approved_vals: np.ndarray (1..enrolled)
          - grade_vals: np.ndarray (10.0..profile.grade_max)
          - score_grid: 2D array [len(grade_vals), len(approved_vals)] of Stage 2 staying scores
          - zero_approved_score: float (score if 0 subjects passed, grade = 0)
          - best_score: float
          - targets: dict of recommended minimum / balanced targets to reach LOW risk
        """
        row = self._as_df(raw_1b).iloc[0]
        profile = self.course_profile(int(row['Course']))

        if not profile.has_sem1_data:
            return {
                'has_sem1_data': False,
                'profile': profile,
                'fix_finances': fix_finances,
                'reason': (
                    f"Historical 1st-semester subject/grade records for {profile.course_name} "
                    f"are mostly recorded as zero in our dataset ({profile.zero_enrolled_rate:.0%} of records), "
                    f"so a reliable quantitative 1st-semester grade target cannot be generated for this programme."
                ),
            }

        n_enr = int(enrolled) if enrolled is not None else profile.typical_enrolled
        n_enr = max(1, n_enr)
        approved_vals = np.arange(1, n_enr + 1, dtype=int)
        grade_vals = np.round(
            np.arange(profile.grade_min, profile.grade_max + 1e-6, grade_step), 2
        )

        # Build batch of all plausible scenarios + the (approved=0, grade=0) baseline
        candidates = [self._build_s2_row(row, profile, n_enr, 0, 0.0, fix_finances=fix_finances)]
        for g in grade_vals:
            for ap in approved_vals:
                candidates.append(self._build_s2_row(row, profile, n_enr, int(ap), float(g), fix_finances=fix_finances))

        cand_df = pd.DataFrame(candidates)[self.R_train_s2.columns]
        scores = self.staying_scores_s2(cand_df)

        zero_score = float(scores[0])
        grid = scores[1:].reshape(len(grade_vals), len(approved_vals))

        # Find reachable targets for LOW risk (staying score > 0.65) and MEDIUM risk (> 0.35)
        low_thresh = A.STAY_BANDS[2]   # 0.65
        med_thresh = A.STAY_BANDS[1]   # 0.35

        def _extract_pareto(thresh: float) -> List[dict]:
            """For each approved count, find the lowest plausible grade where score stays > thresh."""
            opts = []
            for j, ap in enumerate(approved_vals):
                col = grid[:, j]
                for i in range(len(grade_vals)):
                    # Require the target cell AND the higher-grade tail in this column to stay > thresh
                    if col[i] > thresh and np.all(col[i:] > thresh - 0.01):
                        opts.append({
                            'approved': int(ap),
                            'enrolled': n_enr,
                            'min_grade': float(grade_vals[i]),
                            'score': float(col[i]),
                        })
                        break
            return opts

        low_options = _extract_pareto(low_thresh)
        med_options = _extract_pareto(med_thresh)

        # Sensible academic floor: don't recommend passing fewer than half the enrolled load
        min_sane_approved = max(1, int(np.ceil(n_enr * 0.5)))

        def _pick_targets(options: List[dict]) -> Tuple[Optional[dict], Optional[dict]]:
            if not options:
                return None, None
            sane = [o for o in options if o['approved'] >= min_sane_approved] or options
            realistic = [o for o in sane if o['min_grade'] <= 14.0]
            primary = realistic[0] if realistic else sane[0]
            alt = None
            for o in reversed(sane):
                if o['approved'] != primary['approved'] and o['min_grade'] < primary['min_grade']:
                    alt = o
                    break
            if alt is None and len(sane) > 1:
                alt = sane[-1] if sane[-1]['approved'] != primary['approved'] else sane[0]
            return primary, alt

        primary_target, alt_target = _pick_targets(low_options)
        med_target, _ = _pick_targets(med_options)

        max_score = float(grid.max())
        near_max = np.argwhere(grid >= max_score - 0.005)
        # Prefer full load / cleanest scenario among tied maxima
        best_i, best_j = near_max[-1]
        best_scenario = {
            'approved': int(approved_vals[best_j]),
            'enrolled': n_enr,
            'grade': float(grade_vals[best_i]),
            'score': float(grid[best_i, best_j]),
            'risk_level': str(A.risk_level(float(grid[best_i, best_j]))),
        }

        return {
            'has_sem1_data': True,
            'profile': profile,
            'enrolled': n_enr,
            'fix_finances': fix_finances,
            'approved_vals': approved_vals,
            'grade_vals': grade_vals,
            'score_grid': grid,
            'zero_approved_score': zero_score,
            'low_options': low_options,
            'med_options': med_options,
            'primary_target': primary_target,
            'alt_target': alt_target,
            'med_target': med_target,
            'best_scenario': best_scenario,
        }

    def simulate_single_sem1(
        self,
        raw_1b: pd.Series | pd.DataFrame,
        enrolled: int,
        approved: int,
        grade: float,
    ) -> dict:
        """Predict Stage 2 risk for one specific advisor 'What-If' Semester 1 plan."""
        row = self._as_df(raw_1b).iloc[0]
        profile = self.course_profile(int(row['Course']))
        cand = pd.DataFrame([self._build_s2_row(row, profile, enrolled, approved, grade, fix_finances=False)])
        score = float(self.staying_scores_s2(cand[self.R_train_s2.columns])[0])
        return self.band_info(score, stage='2')

    # ------------------------------------------------------------------
    # Peer Precedents (Case-Based Evidence from Training Data)
    # ------------------------------------------------------------------

    def find_successful_peers(self, raw_1b: pd.Series | pd.DataFrame, k: int = 8) -> dict:
        """Find k most similar historical students who continued (did not drop out)."""
        row = self._as_df(raw_1b).iloc[0]
        course_code = int(row['Course'])
        enr_col = 'Curricular units 1st sem (enrolled)'
        app_col = 'Curricular units 1st sem (approved)'
        grd_col = 'Curricular units 1st sem (grade)'

        stay_mask = (np.asarray(self.y_train) == 0) & (self.R_train_s2[enr_col].to_numpy() > 0)
        same_course_mask = stay_mask & (self.R_train_1b['Course'].to_numpy() == course_code)

        # Prefer peers from the same course with similar starting Stage 1B risk
        student_score = self.staying_score_1b(row)
        similar_risk_mask = same_course_mask & (np.abs(self.scores_train_1b - student_score) <= 0.25)

        if similar_risk_mask.sum() >= max(5, k):
            pool_mask = similar_risk_mask
            scope_desc = 'same programme & similar starting risk'
        elif same_course_mask.sum() >= 5:
            pool_mask = same_course_mask
            scope_desc = 'same programme'
        else:
            pool_mask = stay_mask
            scope_desc = 'across programmes (too few records in this course)'

        pool_idx = np.where(pool_mask)[0]
        if len(pool_idx) == 0:
            return {'available': False}

        vec = self._peer_scaler.transform(
            pd.DataFrame([row[PEER_NUMERIC_FEATURES].astype(float)])
        )[0]
        diffs = self._peer_train_matrix[pool_idx] - vec
        dists = np.linalg.norm(diffs, axis=1)
        # Small bonus for matching application mode
        app_mismatch = (self.R_train_1b['Application mode'].iloc[pool_idx].to_numpy() != int(row['Application mode']))
        dists = dists + 0.35 * app_mismatch.astype(float)

        top_local = np.argsort(dists)[: min(k, len(pool_idx))]
        chosen = self.R_train_s2.iloc[pool_idx[top_local]]

        grades_pos = chosen.loc[chosen[grd_col] > 0, grd_col]
        return {
            'available': True,
            'n_peers': int(len(chosen)),
            'scope': scope_desc,
            'median_enrolled': float(chosen[enr_col].median()),
            'median_approved': float(chosen[app_col].median()),
            'median_grade': float(grades_pos.median()) if len(grades_pos) else 0.0,
            'min_approved': int(chosen[app_col].min()),
            'max_approved': int(chosen[app_col].max()),
        }

    # ------------------------------------------------------------------
    # Plain-Language Advisor Guidance (Text + HTML)
    # ------------------------------------------------------------------

    @staticmethod
    def _strength_word(abs_impact: float) -> str:
        if abs_impact >= 0.08:
            return 'Strong'
        if abs_impact >= 0.03:
            return 'Moderate'
        return 'Mild'

    def conversation_starters(self, raw_1b: pd.Series, factors_df: pd.DataFrame) -> List[str]:
        """Generate 2-4 practical, empathetic prompts for the advisor's meeting."""
        prompts: List[str] = []
        if int(raw_1b['Tuition fees up to date']) == 0 or int(raw_1b['Debtor']) == 1:
            prompts.append(
                'Check financial situation early: discuss tuition payment plans, debt restructuring, '
                'or emergency financial aid.'
            )
        elif int(raw_1b['Scholarship holder']) == 0:
            fin_neg = factors_df[(factors_df['feature'] == 'Scholarship holder') & (factors_df['impact'] < -0.015)]
            if len(fin_neg):
                prompts.append('Verify whether the student qualifies for a need-based or merit scholarship.')

        if int(raw_1b['Age at enrollment']) >= 23 or int(raw_1b['Daytime/evening attendance']) == 0:
            prompts.append(
                'Ask about work/family commitments and time management; discuss realistic first-semester '
                'course load or evening study support.'
            )

        if float(raw_1b['Admission grade']) < 120 or float(raw_1b['Previous qualification (grade)']) < 120:
            prompts.append(
                'Offer early academic tutoring, peer study groups, or bridge workshops before midterms.'
            )

        if int(raw_1b['Displaced']) == 1 or int(raw_1b['International']) == 1:
            prompts.append(
                'Check transition and belonging (housing, local support network, orientation resources).'
            )

        if not prompts:
            prompts.append(
                'Schedule a brief mid-semester check-in to confirm smooth transition and track progress '
                'on first-semester coursework.'
            )
        return prompts[:4]

    def _plan_lines(
        self,
        raw: pd.Series,
        band_1b: dict,
        grid_cur: dict,
        grid_fin: Optional[dict],
        peers: dict,
    ) -> List[str]:
        lines: List[str] = []
        has_fin_issue = (int(raw['Tuition fees up to date']) == 0) or (int(raw['Debtor']) == 1)

        # 1) Financial step if applicable
        if has_fin_issue:
            fixed_raw = raw.copy()
            fixed_raw['Tuition fees up to date'] = 1
            fixed_raw['Debtor'] = 0
            after_fin = self.band_info(self.staying_score_1b(fixed_raw), stage='1b')
            lines.append(
                f"  1) Financial support: Resolving overdue tuition / debt moves the enrollment outlook "
                f"from {band_1b['meta']['label']} to {after_fin['meta']['label']} "
                f"(historically {after_fin['stay_rate']:.0%} continuation rate in that group)."
            )

        # 2) Semester 1 academic target
        step_num = '2)' if has_fin_issue else '1)'
        if not grid_cur['has_sem1_data']:
            lines.append(f"  {step_num} 1st-semester academic targets: {grid_cur['reason']}")
        else:
            prof: CourseProfile = grid_cur['profile']
            n_enr = grid_cur['enrolled']
            safe_rate = self.band_stats_s2['low']['stay_rate']
            small_note = ' (note: small historical sample for this programme)' if prof.small_sample else ''

            if grid_cur['primary_target']:
                t1 = grid_cur['primary_target']
                msg = (
                    f"  {step_num} 1st-semester goal (typical load for {prof.course_name}: {n_enr} subjects{small_note}): "
                    f"Pass at least {t1['approved']} of {n_enr} subjects with an average grade of "
                    f"{t1['min_grade']:.1f}/20 or higher to reach the LOW RISK zone "
                    f"(historically ~{safe_rate:.0%} of students in this zone continue)."
                )
                if grid_cur['alt_target']:
                    t2 = grid_cur['alt_target']
                    msg += (
                        f" Alternative trade-off: pass {t2['approved']} of {n_enr} subjects "
                        f"with an average grade of {t2['min_grade']:.1f}/20+."
                    )
                lines.append(msg)
            else:
                best = grid_cur['best_scenario']
                med_t = grid_cur.get('med_target')
                med_rate = self.band_stats_s2['medium']['stay_rate']
                if med_t is not None and band_1b['level'] == 'high':
                    lines.append(
                        f"  {step_num} 1st-semester goal ({prof.course_name}, {n_enr} subjects{small_note}): "
                        f"Pass at least {med_t['approved']} of {n_enr} subjects with an average grade of "
                        f"{med_t['min_grade']:.1f}/20+ to move out of HIGH RISK into MEDIUM RISK "
                        f"(historically ~{med_rate:.0%} continuation). "
                        f"Grades alone do not reach LOW RISK without additional support."
                    )
                else:
                    lines.append(
                        f"  {step_num} 1st-semester goal ({prof.course_name}, {n_enr} subjects{small_note}): "
                        f"With current status, realistic 1st-semester grades alone "
                        f"(up to {best['approved']}/{n_enr} subjects at {best['grade']:.1f}/20) reach "
                        f"{RISK_META[best['risk_level']]['label']} rather than LOW RISK."
                    )

            # Compare with finances resolved if applicable
            if grid_fin is not None and grid_fin.get('has_sem1_data') and grid_fin.get('primary_target'):
                tf = grid_fin['primary_target']
                if not grid_cur['primary_target'] or (
                    tf['approved'] < grid_cur['primary_target']['approved']
                    or tf['min_grade'] < grid_cur['primary_target']['min_grade']
                ):
                    lines.append(
                        f"     -> Combined with resolving tuition/debt, reaching LOW RISK becomes easier: "
                        f"pass at least {tf['approved']} of {n_enr} subjects with an average grade of "
                        f"{tf['min_grade']:.1f}/20+."
                    )

        # 3) Peer precedents
        if peers.get('available') and grid_cur['has_sem1_data']:
            lines.append(
                f"  • Real-world benchmark ({peers['n_peers']} similar students who stayed — {peers['scope']}): "
                f"median {peers['median_approved']:.0f} of {peers['median_enrolled']:.0f} subjects passed, "
                f"median 1st-semester grade {peers['median_grade']:.1f}/20."
            )

        return lines

    def text_brief(
        self,
        raw_1b: pd.Series | pd.DataFrame,
        student_id: Optional[int] = None,
        student_pos: Optional[int] = None,
        actual_outcome: Optional[int] = None,
        enrolled_override: Optional[int] = None,
    ) -> str:
        """Complete, jargon-free plain-text advisor report (copy-paste / print friendly)."""
        row = self._as_df(raw_1b).iloc[0]
        score_1b = self.staying_score_1b(row)
        band_1b = self.band_info(score_1b, stage='1b')
        factors = self.explain_factors(row, student_pos=student_pos)

        has_fin_issue = (int(row['Tuition fees up to date']) == 0) or (int(row['Debtor']) == 1)
        grid_cur = self.simulate_sem1_grid(row, enrolled=enrolled_override, fix_finances=False)
        grid_fin = (
            self.simulate_sem1_grid(row, enrolled=enrolled_override, fix_finances=True)
            if has_fin_issue
            else None
        )
        peers = self.find_successful_peers(row)
        prompts = self.conversation_starters(row, factors)

        title_id = f'Student #{student_id}' if student_id is not None else 'Custom / Incoming Student'
        course_name = A.decode('Course', row['Course'], max_len=55)
        att_name = A.decode('Daytime/evening attendance', row['Daytime/evening attendance'])

        lines = [
            f'=== ADVISOR BRIEFING: {title_id} ===',
            f'Programme: {course_name} ({att_name}) | Age at enrollment: {int(row["Age at enrollment"])}',
            '',
            f'RISK ASSESSMENT: {band_1b["meta"]["label"]}',
            f'  In our historical student cohort, {band_1b["stay_rate"]:.0%} of students in this risk group '
            f'continued their studies ({band_1b["dropout_rate"]:.0%} dropped out).',
            '',
            'KEY FACTORS INCREASING RISK (Negative):',
        ]

        neg = factors[factors['impact'] < -0.008].head(4)
        if len(neg):
            for _, r in neg.iterrows():
                tag = '[Actionable]' if r['actionable'] else '[Fixed background]'
                strength = self._strength_word(r['abs_impact'])
                extra = f" -> {r['action_hint']}" if r['action_hint'] else ''
                note = f" ({r['note']})" if r['note'] else ''
                lines.append(f"  - {r['label']}: {r['value']}  [{strength} risk factor] {tag}{note}{extra}")
        else:
            lines.append('  - No notable negative risk factors at enrollment.')

        lines += ['', 'KEY PROTECTIVE FACTORS (Positive):']
        pos = factors[factors['impact'] > 0.008].head(4)
        if len(pos):
            for _, r in pos.iterrows():
                strength = self._strength_word(r['abs_impact'])
                lines.append(f"  + {r['label']}: {r['value']}  [{strength} protective factor]")
        else:
            lines.append('  + No strong protective factors stand out at enrollment.')

        lines += ['', 'RECOMMENDED ACTION PLAN & 1ST-SEMESTER TARGETS:']
        lines += self._plan_lines(row, band_1b, grid_cur, grid_fin, peers)

        lines += ['', 'SUGGESTED TALKING POINTS FOR ADVISING MEETING:']
        for p in prompts:
            lines.append(f'  * {p}')

        if actual_outcome is not None:
            outcome_txt = 'Dropped out' if int(actual_outcome) == 1 else 'Continued / Graduated'
            lines += ['', f'[Historical record — for validation only]: {outcome_txt}']

        return '\n'.join(lines)

    def html_brief(
        self,
        raw_1b: pd.Series | pd.DataFrame,
        student_id: Optional[int] = None,
        student_pos: Optional[int] = None,
        actual_outcome: Optional[int] = None,
        enrolled_override: Optional[int] = None,
    ) -> str:
        """Clean, card-based HTML briefing for the interactive Jupyter advisor dashboard."""
        row = self._as_df(raw_1b).iloc[0]
        score_1b = self.staying_score_1b(row)
        band_1b = self.band_info(score_1b, stage='1b')
        meta = band_1b['meta']
        factors = self.explain_factors(row, student_pos=student_pos)

        has_fin_issue = (int(row['Tuition fees up to date']) == 0) or (int(row['Debtor']) == 1)
        grid_cur = self.simulate_sem1_grid(row, enrolled=enrolled_override, fix_finances=False)
        grid_fin = (
            self.simulate_sem1_grid(row, enrolled=enrolled_override, fix_finances=True)
            if has_fin_issue
            else None
        )
        peers = self.find_successful_peers(row)
        prompts = self.conversation_starters(row, factors)

        title_id = f'Student #{student_id}' if student_id is not None else 'Custom / What-If Student'
        course_name = html.escape(A.decode('Course', row['Course'], max_len=60))
        att_name = html.escape(A.decode('Daytime/evening attendance', row['Daytime/evening attendance']))

        def _factor_items(sub_df: pd.DataFrame, is_risk: bool) -> str:
            if len(sub_df) == 0:
                return '<li style="color:#666;">None notable at enrollment.</li>'
            items = []
            for _, r in sub_df.iterrows():
                strength = self._strength_word(r['abs_impact'])
                badge = (
                    '<span style="background:#d6eaf8;color:#1b4f72;padding:1px 6px;border-radius:4px;'
                    'font-size:11px;margin-left:6px;">Actionable</span>'
                    if r['actionable']
                    else '<span style="background:#f2f3f4;color:#555;padding:1px 6px;border-radius:4px;'
                    'font-size:11px;margin-left:6px;">Fixed</span>'
                )
                note = (
                    f'<div style="font-size:11.5px;color:#7d6608;margin-top:2px;">Note: {html.escape(r["note"])}</div>'
                    if r['note']
                    else ''
                )
                hint = (
                    f'<div style="font-size:12px;color:#1b4f72;margin-top:2px;">Advisor action: {html.escape(r["action_hint"])}</div>'
                    if (is_risk and r['action_hint'])
                    else ''
                )
                items.append(
                    f'<li style="margin-bottom:6px;"><b>{html.escape(r["label"])}</b>: '
                    f'{html.escape(str(r["value"]))} '
                    f'<span style="color:#666;font-size:12px;">({strength})</span>{badge}{note}{hint}</li>'
                )
            return ''.join(items)

        neg_html = _factor_items(factors[factors['impact'] < -0.008].head(4), is_risk=True)
        pos_html = _factor_items(factors[factors['impact'] > 0.008].head(4), is_risk=False)

        plan_html = ''.join(
            f'<li style="margin-bottom:6px;">{html.escape(line.strip())}</li>'
            for line in self._plan_lines(row, band_1b, grid_cur, grid_fin, peers)
        )
        prompts_html = ''.join(f'<li style="margin-bottom:4px;">{html.escape(p)}</li>' for p in prompts)

        outcome_banner = ''
        if actual_outcome is not None:
            out_txt = 'Dropped out' if int(actual_outcome) == 1 else 'Continued / Graduated'
            outcome_banner = (
                f'<div style="margin-top:10px;font-size:12px;color:#555;border-top:1px solid #e5e7eb;'
                f'padding-top:6px;">Historical validation outcome (not known at enrollment): <b>{out_txt}</b></div>'
            )

        return f'''
        <div style="font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:960px;
                    border:1px solid #d5d8dc;border-radius:10px;padding:16px 20px;background:#ffffff;color:#1f2937;">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;
                      background:{meta["bg"]};border:1px solid {meta["border"]};border-radius:8px;padding:12px 16px;">
            <div>
              <div style="font-size:18px;font-weight:700;">{html.escape(title_id)}</div>
              <div style="font-size:13px;color:#4b5563;margin-top:2px;">
                {course_name} ({att_name}) &middot; Age {int(row["Age at enrollment"])} &middot;
                Admission grade {float(row["Admission grade"]):.1f}/200
              </div>
            </div>
            <div style="text-align:right;">
              <span style="display:inline-block;background:{meta["color"]};color:#fff;font-weight:700;
                           padding:4px 12px;border-radius:999px;font-size:13px;">{meta["label"]}</span>
              <div style="font-size:12.5px;color:#374151;margin-top:4px;">
                Historically in this group: <b>{band_1b["stay_rate"]:.0%} continued</b>
                ({band_1b["dropout_rate"]:.0%} dropped out)
              </div>
            </div>
          </div>

          <div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:14px;">
            <div style="background:#fdf2f2;border:1px solid #f5c6cb;border-radius:8px;padding:12px 14px;">
              <div style="font-weight:700;color:#922b21;margin-bottom:6px;">Pushes Toward Dropout (Negative)</div>
              <ul style="margin:0;padding-left:18px;font-size:13px;">{neg_html}</ul>
            </div>
            <div style="background:#f0faf4;border:1px solid #b7e4c7;border-radius:8px;padding:12px 14px;">
              <div style="font-weight:700;color:#1e8449;margin-bottom:6px;">Helps Student Stay (Positive)</div>
              <ul style="margin:0;padding-left:18px;font-size:13px;">{pos_html}</ul>
            </div>
          </div>

          <div style="background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px;padding:12px 16px;margin-top:14px;">
            <div style="font-weight:700;color:#1e3a8a;margin-bottom:6px;">Recommended Action Plan &amp; 1st-Semester Goals</div>
            <ul style="margin:0;padding-left:18px;font-size:13.5px;line-height:1.45;">{plan_html}</ul>
          </div>

          <div style="margin-top:12px;padding:8px 12px;background:#fffbeb;border:1px solid #fde68a;border-radius:8px;">
            <div style="font-weight:700;color:#92400e;font-size:13px;margin-bottom:4px;">Suggested Advising Conversation Points</div>
            <ul style="margin:0;padding-left:18px;font-size:13px;">{prompts_html}</ul>
          </div>
          {outcome_banner}
        </div>
        '''

    # ------------------------------------------------------------------
    # Clean, Advisor-Friendly Visualizations
    # ------------------------------------------------------------------

    def plot_cohort_overview(self):
        """Two-panel cohort overview: risk group sizes and real historical dropout rates."""
        levels = ['high', 'medium', 'low']
        labels = [RISK_META[l]['label'] for l in levels]
        colors = [RISK_META[l]['color'] for l in levels]
        counts = [self.band_stats_1b[l]['n'] for l in levels]
        drop_pcts = [self.band_stats_1b[l]['dropout_rate'] * 100 for l in levels]
        stay_pcts = [self.band_stats_1b[l]['stay_rate'] * 100 for l in levels]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))

        bars1 = ax1.bar(labels, counts, color=colors, alpha=0.88, width=0.55)
        ax1.set_title('Incoming Students by Risk Group (Test Cohort)', fontweight='bold')
        ax1.set_ylabel('Number of students')
        ax1.set_ylim(0, max(counts) * 1.18)
        for b, c in zip(bars1, counts):
            ax1.text(b.get_x() + b.get_width() / 2, c + max(counts) * 0.02, f'{c}', ha='center', fontweight='bold')

        x = np.arange(len(levels))
        ax2.bar(x, stay_pcts, color='#2e8b57', alpha=0.85, label='Continued / Graduated', width=0.55)
        ax2.bar(x, drop_pcts, bottom=stay_pcts, color='#c0392b', alpha=0.85, label='Dropped Out', width=0.55)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels)
        ax2.set_ylim(0, 108)
        ax2.set_ylabel('Historical outcome (%)')
        ax2.set_title('What Each Risk Group Means in Practice', fontweight='bold')
        ax2.legend(loc='upper right', frameon=True)
        for xi, sp, dp in zip(x, stay_pcts, drop_pcts):
            if sp >= 12:
                ax2.text(xi, sp / 2, f'{sp:.0f}%\nstayed', ha='center', va='center', color='white', fontweight='bold', fontsize=9)
            if dp >= 12:
                ax2.text(xi, sp + dp / 2, f'{dp:.0f}%\ndropped', ha='center', va='center', color='white', fontweight='bold', fontsize=9)

        for ax in (ax1, ax2):
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        plt.tight_layout()
        plt.show()

    def plot_student_factors(self, factors_df: pd.DataFrame, top_n: int = 8, title: str = 'Main Positive & Negative Factors'):
        """Diverging horizontal bar chart (green right = helps stay, red left = risk)."""
        d = factors_df[factors_df['abs_impact'] > 0.004].head(top_n).iloc[::-1].copy()
        if len(d) == 0:
            print('No individual factor moves the risk assessment noticeably.')
            return

        vals = d['impact'].to_numpy() * 100
        colors = ['#2e8b57' if v >= 0 else '#c0392b' for v in vals]
        y_labels = [
            f"{r['label']}: {r['value']}" + ('  ★' if r['actionable'] else '')
            for _, r in d.iterrows()
        ]

        fig, ax = plt.subplots(figsize=(9.5, 0.52 * len(d) + 1.6))
        y = np.arange(len(d))
        ax.barh(y, vals, color=colors, height=0.62, alpha=0.9)
        ax.axvline(0, color='#333333', lw=1.0)
        ax.set_yticks(y)
        ax.set_yticklabels(y_labels, fontsize=9.5)

        lim = max(12.0, float(np.abs(vals).max()) * 1.28)
        ax.set_xlim(-lim, lim)
        for yi, v in zip(y, vals):
            offset = lim * 0.025 * (1 if v >= 0 else -1)
            ha = 'left' if v >= 0 else 'right'
            ax.text(v + offset, yi, f'{v:+.1f}', va='center', ha=ha, fontsize=8.5, color='#222222', fontweight='bold')

        ax.set_xlabel('← Pushes toward dropout   |   Helps student stay →   (relative score points)')
        ax.set_title(f'{title}   (★ = advisor can act on this)', fontweight='bold', loc='left')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        plt.show()

    def plot_coalition_overview(self, coal_res: pd.DataFrame, title: str = 'Big Picture: Which Life/Study Areas Matter Most?'):
        """Advisor-friendly Coalition CIU chart translating CI/CU into plain English."""
        r = coal_res.sort_values('CI', ascending=True).reset_index(drop=True)
        y = np.arange(len(r))
        cmap = plt.get_cmap('RdYlGn')

        def _standing(cu: float) -> str:
            if cu < 0.30:
                return 'Weak standing'
            if cu < 0.65:
                return 'Mixed / average'
            return 'Strong standing'

        fig, ax = plt.subplots(figsize=(9.5, 0.62 * len(r) + 1.6))
        ax.barh(y, r['CI'] * 100, color='#eceff1', edgecolor='#90a4ae', height=0.70, label='How much this area can matter')
        ax.barh(
            y,
            r['CI'] * r['CU'] * 100,
            color=[cmap(float(cu)) for cu in r['CU']],
            height=0.42,
            label='Student’s current standing (green = strong, red = weak)',
        )
        ax.set_yticks(y)
        ax.set_yticklabels(r['concept'], fontsize=9.5, fontweight='bold')
        xmax = max(25.0, float(r['CI'].max()) * 100 * 1.55)
        ax.set_xlim(0, xmax)

        for yi, (_, rr) in zip(y, r.iterrows()):
            ax.text(
                rr['CI'] * 100 + xmax * 0.015,
                yi,
                f"{_standing(float(rr['CU']))}  (impact up to {rr['CI']*100:.0f} pts)",
                va='center',
                fontsize=8.5,
                color='#333333',
            )

        ax.set_xlabel('How much this area can move the student’s outlook (grey = total range, color = current position)')
        ax.set_title(title, fontweight='bold', loc='left')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        plt.show()

    def plot_sem1_goal_map(
        self,
        grid_result: dict,
        peer_stats: Optional[dict] = None,
        title: Optional[str] = None,
    ):
        """2D Semester 1 Safety Map (Subjects Passed x Average Grade -> Risk Zone)."""
        if not grid_result.get('has_sem1_data'):
            fig, ax = plt.subplots(figsize=(8.5, 2.2))
            ax.axis('off')
            ax.text(
                0.5, 0.5, grid_result.get('reason', 'Semester 1 target map unavailable for this course.'),
                ha='center', va='center', wrap=True, fontsize=10.5,
                bbox=dict(boxstyle='round,pad=0.8', facecolor='#fef9e7', edgecolor='#f5cba7'),
            )
            plt.tight_layout()
            plt.show()
            return

        prof: CourseProfile = grid_result['profile']
        ap_vals = grid_result['approved_vals']
        gr_vals = grid_result['grade_vals']
        scores = grid_result['score_grid']  # shape (n_grades, n_approved)

        # Discretize into 3 clear advisor zones: 0 = High Risk, 1 = Medium Risk, 2 = Low Risk (Safe)
        zones = np.zeros_like(scores, dtype=int)
        zones[scores > A.STAY_BANDS[1]] = 1
        zones[scores > A.STAY_BANDS[2]] = 2

        cmap = ListedColormap(['#f1948a', '#f9e79f', '#82e0aa'])

        fig, ax = plt.subplots(figsize=(9.2, max(4.6, 0.36 * len(gr_vals) + 1.4)))
        ax.imshow(zones, origin='lower', aspect='auto', cmap=cmap, vmin=0, vmax=2)

        # Cell borders & concise zone letter or indicator
        for i in range(len(gr_vals)):
            for j in range(len(ap_vals)):
                lbl = ['HIGH', 'MED', 'SAFE'][zones[i, j]]
                col = ['#78281f', '#7d6608', '#145a32'][zones[i, j]]
                ax.text(j, i, lbl, ha='center', va='center', fontsize=7.5, color=col, fontweight='bold')

        # Mark recommended primary target
        if grid_result.get('primary_target'):
            t = grid_result['primary_target']
            j_t = int(np.argmin(np.abs(ap_vals - t['approved'])))
            i_t = int(np.argmin(np.abs(gr_vals - t['min_grade'])))
            ax.scatter([j_t], [i_t], marker='*', s=280, color='#1b4f72', edgecolor='white', linewidth=1.2, zorder=6,
                       label=f"Recommended min. target ({t['approved']}/{t['enrolled']} subj., {t['min_grade']:.1f}/20)")

        # Mark median of similar successful peers (if within plotted range)
        if peer_stats and peer_stats.get('available'):
            p_ap = peer_stats['median_approved']
            p_gr = peer_stats['median_grade']
            if ap_vals[0] <= p_ap <= ap_vals[-1] and gr_vals[0] <= p_gr <= gr_vals[-1]:
                j_p = float(np.interp(p_ap, ap_vals, np.arange(len(ap_vals))))
                i_p = float(np.interp(p_gr, gr_vals, np.arange(len(gr_vals))))
                ax.scatter([j_p], [i_p], marker='o', s=110, facecolor='white', edgecolor='#1f2937', linewidth=2.0, zorder=6,
                           label=f"Similar peers who stayed (median {p_ap:.0f} subj., {p_gr:.1f}/20)")

        ax.set_xticks(np.arange(len(ap_vals)))
        ax.set_xticklabels([f"{ap} / {grid_result['enrolled']}" for ap in ap_vals], fontsize=9.5)
        ax.set_yticks(np.arange(len(gr_vals)))
        ax.set_yticklabels([f"{g:.1f}" for g in gr_vals], fontsize=9)
        ax.set_xlabel('Subjects Passed in Semester 1 (out of enrolled load)', fontsize=10, fontweight='bold')
        ax.set_ylabel('1st-Semester Average Grade (0–20 scale)', fontsize=10, fontweight='bold')

        # Subtle gridlines between cells
        ax.set_xticks(np.arange(-0.5, len(ap_vals), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(gr_vals), 1), minor=True)
        ax.grid(which='minor', color='white', linestyle='-', linewidth=1.2)
        ax.tick_params(which='minor', bottom=False, left=False)

        low_stay = self.band_stats_s2['low']['stay_rate']
        med_stay = self.band_stats_s2['medium']['stay_rate']
        high_stay = self.band_stats_s2['high']['stay_rate']

        handles = [
            mpatches.Patch(color='#82e0aa', label=f'SAFE / Low Risk (~{low_stay:.0%} historically stayed)'),
            mpatches.Patch(color='#f9e79f', label=f'Borderline / Medium (~{med_stay:.0%} historically stayed)'),
            mpatches.Patch(color='#f1948a', label=f'High Risk (~{high_stay:.0%} historically stayed)'),
        ]
        existing_handles, _ = ax.get_legend_handles_labels()
        ax.legend(handles=handles + existing_handles, loc='upper left', bbox_to_anchor=(1.01, 1.0), frameon=True, fontsize=8.5)

        fin_suffix = '  [Assuming tuition/debt resolved]' if grid_result.get('fix_finances') else ''
        ax.set_title(
            title or f"1st-Semester Goal Map — {prof.course_name}{fin_suffix}",
            fontweight='bold',
            loc='left',
        )
        plt.tight_layout()
        plt.show()
