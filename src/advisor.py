"""Turn model explanations into something a school advisor can read (data.csv dataset).

- readable feature names and decoded values ("Course = Nursing" instead of "Course = 9500")
- one-hot columns added back into the original feature
- risk levels + a table that says what a score means in practice
- a short written report per student

Direction: we explain the score for STAYING (= 1 - dropout risk score), like the
CIU notebook. Positive SHAP values help the student stay, negative ones push
towards dropout: a waterfall full of negative (blue) bars = likely dropout.
For a binary model SHAP(stay) = -SHAP(dropout), so this is the same explanation
with the sign flipped. The model itself is unchanged (still trained on Dropout = 1).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from .codebook import CODEBOOK
from .train_stages import DEFAULT_ONEHOT_FEATURES, load_data

FEATURE_LABELS = {
    'Tuition fees up to date': 'Tuition fees paid up to date',
    'Debtor': 'Has unpaid debts to the university',
    'Scholarship holder': 'Has a scholarship',
    'Age at enrollment': 'Age at enrollment',
    'Application mode': 'How they applied',
    'Application order': 'Course was their n-th choice (0 = first)',
    'Course': 'Course',
    'Daytime/evening attendance': 'Class time',
    'Previous qualification': 'Previous school degree',
    'Previous qualification (grade)': 'Grade of previous degree (0-200)',
    'Admission grade': 'Admission grade (0-200)',
    'Nacionality': 'Nationality',
    'Displaced': 'Moved away from home to study',
    'Educational special needs': 'Has special educational needs',
    'International': 'International student',
    'Unemployment rate': 'Unemployment rate at enrollment (%)',
    'Inflation rate': 'Inflation rate at enrollment (%)',
    'GDP': 'GDP growth at enrollment (%)',
}

# What an advisor can actually do something about.
ADVISOR_ACTIONS = {
    'Tuition fees up to date': 'talk about a payment plan / financial aid',
    'Debtor': 'refer to financial counselling',
    'Scholarship holder': 'check scholarship eligibility',
}


def label(feature):
    return FEATURE_LABELS.get(feature, feature)


def decode(feature, value, max_len=38):
    """Human-readable value of one feature, e.g. ('Course', 9500) -> 'Nursing'."""
    if pd.isna(value):
        return 'unknown'
    if feature in CODEBOOK:
        text = CODEBOOK[feature].get(int(value), str(value))
        text = text[0].upper() + text[1:]
        return text if len(text) <= max_len else text[: max_len - 1] + '…'
    return f'{value:.2f}'.rstrip('0').rstrip('.') if isinstance(value, float) else str(value)


def raw_rows(X):
    """Original (not encoded) rows for the students in X - matched by index."""
    X_all, _ = load_data()
    return X_all.loc[X.index]


# ---------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------

OUTCOMES = {'stay': 0, 'dropout': 1}  # class label in the target 'Excluded'


def shap_values(model, X, outcome='stay'):
    """SHAP values (tree-path-dependent TreeExplainer) for one class.

    outcome='stay' (default): explain the score for staying. Positive = helps the
    student stay, negative = pushes towards dropout.
    outcome='dropout': explain the dropout risk score (all signs flipped).
    """
    expl = shap.TreeExplainer(model)(X)
    return expl[:, :, list(model.classes_).index(OUTCOMES[outcome])]


def per_original_feature(expl, onehot_features=DEFAULT_ONEHOT_FEATURES):
    """SHAP values as a DataFrame with one column per *original* feature.
    One-hot columns ('Course_9500', 'Course_171', ...) are summed into 'Course'."""
    values = pd.DataFrame(expl.values, columns=expl.feature_names)
    groups = {f: [c for c in values.columns if c.startswith(f + '_')] for f in onehot_features}
    groups = {f: cols for f, cols in groups.items() if cols}
    if not groups:
        return values
    summed = pd.DataFrame({f: values[cols].sum(axis=1) for f, cols in groups.items()})
    return pd.concat([values.drop(columns=sum(groups.values(), [])), summed], axis=1)


def for_advisor(expl, X, onehot_features=DEFAULT_ONEHOT_FEATURES):
    """Explanation with original features, readable names and decoded values.

    expl : SHAP values for the rows of X (from `shap_values`)
    X    : the table the model saw (plain or one-hot), used to find the raw rows
    """
    values = per_original_feature(expl, onehot_features)
    raw = raw_rows(X)[values.columns]
    data = np.array([[decode(c, v) for c, v in row.items()] for _, row in raw.iterrows()], dtype=object)
    return shap.Explanation(values=values.to_numpy(), base_values=expl.base_values, data=data,
                            feature_names=[label(c) for c in values.columns])


def global_importance(expl, onehot_features=DEFAULT_ONEHOT_FEATURES):
    """Mean |SHAP| per original feature (how much each feature moves the score on average)."""
    return per_original_feature(expl, onehot_features).abs().mean().sort_values(ascending=False)


def feature_groups(columns, onehot_features=DEFAULT_ONEHOT_FEATURES):
    """Original feature -> model columns, e.g. {'Course': ['Course_33', ...], 'Age at enrollment': ['Age at enrollment']}."""
    groups = {}
    for c in columns:
        owner = next((f for f in onehot_features if c.startswith(f + '_')), c)
        groups.setdefault(owner, []).append(c)
    return groups


def grouped_permutation_importance(model, X, y, groups=None, scoring='roc_auc', n_repeats=10, random_state=42):
    """Permutation feature importance per *original* feature.

    All columns of a group are shuffled together (the same row permutation for
    the whole block). For one-hot columns that equals shuffling the original
    'Course' column before encoding: every student still has exactly one course.
    Shuffling Course_9500 on its own would create students with two or no
    courses, and would split Course's importance over 17 columns.

    groups : dict name -> columns, defaults to `feature_groups(X.columns)`.
    Returns a DataFrame (importance = mean drop in score, std) sorted by importance.
    """
    from sklearn.metrics import get_scorer

    groups = groups or feature_groups(X.columns)
    scorer = get_scorer(scoring)
    rng = np.random.default_rng(random_state)
    baseline = scorer(model, X, y)
    rows = []
    for name, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            X_perm[cols] = X[cols].to_numpy()[rng.permutation(len(X))]
            drops.append(baseline - scorer(model, X_perm, y))
        rows.append({'feature': name, 'importance': np.mean(drops), 'std': np.std(drops)})
    return pd.DataFrame(rows).set_index('feature').sort_values('importance', ascending=False)


def plot_global_importance(importance, top=12, title='What moves the score the most'):
    d = importance.head(top).iloc[::-1] * 100
    plt.figure(figsize=(7, 0.4 * len(d) + 1.2))
    plt.barh([label(f) for f in d.index], d.values, color='#4a86e8')
    plt.xlabel('Average change of the score, up or down (percentage points)')
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_beeswarm(expl, max_display=12):
    """Beeswarm with readable names (needs the numeric explanation, not `for_advisor`)."""
    renamed = shap.Explanation(values=expl.values, base_values=expl.base_values, data=expl.data,
                               feature_names=[label(c) for c in expl.feature_names])
    shap.plots.beeswarm(renamed, max_display=max_display, show=False)
    plt.title('Each dot is one student. Right = helps staying, left = towards dropout.\n'
              'Colour = feature value: red = high, blue = low', fontsize=10)
    plt.show()


def compare_students(advisor_explanations, i, top=8):
    """Side-by-side SHAP points of one student under several models.

    advisor_explanations : dict name -> output of `for_advisor` (same students, same order)
    """
    first = next(iter(advisor_explanations.values()))[i]
    t = pd.DataFrame({'value': first.data}, index=first.feature_names)
    for name, e in advisor_explanations.items():
        t[name] = pd.Series(e[i].values * 100, index=e[i].feature_names).round(1)
    scores = {name: float(e[i].base_values) + float(e[i].values.sum()) for name, e in advisor_explanations.items()}
    t = t.loc[t.drop(columns='value').abs().max(axis=1).sort_values(ascending=False).index[:top]]
    t.loc['= staying score'] = [''] + [f'{s:.0%}' for s in scores.values()]
    return t


# Waterfall colours like CIU: green = helps staying, red = pushes towards dropout.
# shap's style_context is experimental (shap 0.51); fall back to default colours without it.
try:
    from shap.plots._style import style_context as _shap_style
except ImportError:  # pragma: no cover
    from contextlib import nullcontext as _nullcontext

    def _shap_style(**_):
        return _nullcontext()

STAY_COLORS = dict(primary_color_positive='#1a9850', primary_color_negative='#d73027',
                   secondary_color_positive='#91cf60', secondary_color_negative='#fc8d59')


def plot_student(expl_adv, i, title=None, max_display=10):
    """Waterfall for one student. Green bars help staying, red bars push towards dropout."""
    # with _shap_style(**STAY_COLORS):
    shap.plots.waterfall(expl_adv[i], max_display=max_display, show=False)
    plt.title(title or f'Student #{i}')
    plt.show()


# ---------------------------------------------------------------------------
# Risk score in practice
# ---------------------------------------------------------------------------

# Bands on the STAYING score: a low staying score = high dropout risk.
STAY_BANDS = [0, 0.35, 0.65, 1.0]
RISK_LEVELS = ['high', 'medium', 'low']   # dropout risk for each band above


def staying_score(model, X):
    return model.predict_proba(X)[:, list(model.classes_).index(OUTCOMES['stay'])]


def risk_level(staying):
    """Dropout risk level for a staying score: < 35 % high, 35-65 % medium, > 65 % low."""
    return pd.cut(np.atleast_1d(staying), STAY_BANDS, labels=RISK_LEVELS, include_lowest=True)[0]


def risk_table(model, X_test, y_test):
    """For each risk level: how many test students, and how many of them actually dropped out.
    This is what a score means for an advisor (the raw score is not a probability)."""
    t = pd.DataFrame({'level': pd.cut(staying_score(model, X_test), STAY_BANDS, labels=RISK_LEVELS,
                                      include_lowest=True),
                      'dropped_out': np.asarray(y_test)})
    out = t.groupby('level', observed=False).dropped_out.agg(students='size', actually_dropped_out='mean')
    out['actually_dropped_out'] = (out.actually_dropped_out * 100).round(0).astype('Int64').astype(str) + ' %'
    out.index = [f'{lvl} risk (staying score {lo:.0%}-{hi:.0%})'
                 for lvl, lo, hi in zip(RISK_LEVELS, STAY_BANDS, STAY_BANDS[1:])]
    return out


def student_report(expl_adv, i, y=None, top_k=3):
    """Short written explanation of one student, for an advisor (expl_adv must explain 'stay').
    Pass y (= y_test) to also print what actually happened."""
    e = expl_adv[i]
    score = float(e.base_values) + float(e.values.sum())
    order = np.argsort(-np.abs(e.values))
    reverse = {label(k): k for k in ADVISOR_ACTIONS}

    def line(j):
        name, val, sv = e.feature_names[j], e.data[j], e.values[j]
        action = ADVISOR_ACTIONS.get(reverse.get(name))
        hint = f'   -> advisor: {action}' if action and sv < 0 else ''
        return f'  - {name}: {val}  ({sv * 100:+.0f} points){hint}'

    against = [line(j) for j in order if e.values[j] < -0.005][:top_k]
    helps = [line(j) for j in order if e.values[j] > 0.005][:top_k]
    lines = [f'Student #{i}: staying score {score:.0%} -> {risk_level(score).upper()} dropout risk '
             f'(average student: {float(e.base_values):.0%})', '',
             'Works AGAINST staying (pushes towards dropout):', *(against or ['  (nothing notable)']), '',
             'HELPS staying:', *(helps or ['  (nothing notable)'])]
    if y is not None:
        lines += ['', f'What actually happened: {"dropped out" if np.asarray(y)[i] == 1 else "did not drop out"}']
    return '\n'.join(lines)
