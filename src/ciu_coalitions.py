"""CIU with feature coalitions ("intermediate concepts") for the stage 1B model.

A coalition is a group of features that CIU changes TOGETHER:
  CI(coalition) = how much the staying score can move when every feature of the group
                  may take any value, all other features fixed;
  CU(coalition) = how good the student's current combination is among all of those
                  combinations (0 = worst, 1 = best).
A coalition's CI is not the sum of its members' CIs: it can be larger (the features
only matter together) or smaller (they carry the same information).

Sampling: py-ciu tries every combination of codes of a coalition (cartesian product).
For the four parent features that is ~2 million rows, so `CoalitionEstimator` caps it:
random combinations + every combination that really occurs in the training data.
With mode='observed' it ONLY uses combinations that occur in the data (no impossible
students, but also fewer "what-ifs").
"""
from math import prod

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ciu.PerturbationMinMaxEstimator import PerturbationMinMaxEstimator

from . import ciu_explain as C
from .advisor import decode as _decode_canonical, label as _label_canonical
from .codebook import CODEBOOK

PARENTS = ["Mother's qualification", "Father's qualification", "Mother's occupation", "Father's occupation"]
SKILL = ['Previous qualification', 'Previous qualification (grade)', 'Admission grade']
UNIVERSITY = ['Course', 'Daytime/evening attendance', 'Application mode', 'Application order']
PERSONAL = ['Marital status', 'Gender', 'Age at enrollment', 'Nacionality', 'International', 'Displaced',
            'Educational special needs']
FINANCES = ['Debtor', 'Tuition fees up to date', 'Scholarship holder']
ECONOMY = ['Unemployment rate', 'Inflation rate', 'GDP']

# name -> (description, {coalition: [features]})
VARIANTS = {
    'A: your 4 bins': (
        "Parents / Student / University / Skill. Money goes to 'Student' (it is the student's "
        "situation), the economy at enrollment goes to 'University' (it only says WHEN they enrolled).",
        {'Parents': PARENTS,
         'Student': PERSONAL + FINANCES,
         'University': UNIVERSITY + ECONOMY,
         'Skill': SKILL}),
    'B: 4 bins + money + economy': (
        "Same four bins, but money and the economy get their own coalition. Tuition is the strongest "
        "single feature in stage 1B, so inside 'Student' it would hide everything else.",
        {'Parents': PARENTS,
         'Student': PERSONAL,
         'University': UNIVERSITY,
         'Skill': SKILL,
         'Money': FINANCES,
         'Economy': ECONOMY}),
    'C: advisor (can we act on it?)': (
        "Grouped by what an advisor can do about it: money (act now), the study programme (could be "
        "switched), the academic record and the background (fixed), the economy (nobody can).",
        {'Money (advisor can help)': FINANCES,
         'Study programme (could switch)': ['Course', 'Daytime/evening attendance'],
         'Academic record (fixed)': SKILL + ['Application mode', 'Application order'],
         'Background (fixed)': PARENTS + PERSONAL,
         'Economy (no control)': ECONOMY}),
    'D: socio-economic': (
        "Family resources in one group (parents + money + moved away from home), separated from "
        "demographics. Close to how dropout research talks about 'socio-economic status'.",
        {'Family & money': PARENTS + FINANCES + ['Displaced'],
         'Demographics': ['Gender', 'Age at enrollment', 'Marital status', 'Nacionality', 'International',
                          'Educational special needs'],
         'Academic preparation': SKILL,
         'Admission & programme': UNIVERSITY,
         'Economy': ECONOMY}),
    'E: life stage (correlated together)': (
        "Features that go together in the data share a coalition, so CIU does not invent a married "
        "18-year-old 'over 23' applicant. 'Mature student' = age, marital status, application route, "
        "evening classes and previous degree.",
        {'Mature-student profile': ['Age at enrollment', 'Marital status', 'Application mode',
                                    'Daytime/evening attendance', 'Previous qualification'],
         'Grades': ['Previous qualification (grade)', 'Admission grade'],
         'Programme': ['Course', 'Application order'],
         'Parents': PARENTS,
         'Money': FINANCES,
         'Origin': ['Nacionality', 'International', 'Displaced'],
         'Other personal': ['Gender', 'Educational special needs'],
         'Economy': ECONOMY}),
    'F: advisor app (new students)': (
        "Used in the advisor app. The advisor can act on money and on whether the student got their "
        "first-choice course. What the advisor knows about the student (prior education, age, "
        "programme) gets its own group; personal details are kept together in one group whose "
        "features are not shown one by one.",
        {'Money': FINANCES,
         'Course choice': ['Application order'],
         'Prior education': SKILL,
         'Age & entry route': ['Age at enrollment', 'Application mode'],
         'Study programme': ['Course', 'Daytime/evening attendance'],
         'Personal background': [f for f in PERSONAL if f != 'Age at enrollment'] + PARENTS,
         'Economy': ECONOMY}),
}

# Advisor app: coalitions, which ones the advisor can act on, and which ones are not opened
ADVISOR_APP = VARIANTS['F: advisor app (new students)'][1]
ADVISOR_APP_ACTIONABLE = ['Money', 'Course choice']
ADVISOR_APP_HIDDEN = []   # e.g. ['Personal background']: shown as one bar, its features cannot be opened


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------

def _norm(name):
    return name.lower().replace("'", '').replace('’', '').replace(' ', '')


# Column names as the codebook / the variants spell them. data.csv may spell some differently
# (e.g. "Mother occupation" / "Mothers occupation" vs. "Mother's occupation"): `canonical`
# matches names ignoring apostrophes, spaces and capitals.
_KNOWN = {_norm(f): f for f in [*CODEBOOK, *PARENTS, *SKILL, *UNIVERSITY, *PERSONAL, *FINANCES, *ECONOMY]}


def canonical(f):
    return _KNOWN.get(_norm(f), f)


def label(f):
    return _label_canonical(canonical(f))


def decode(f, v, max_len=38):
    return _decode_canonical(canonical(f), v, max_len=max_len)


def resolve(features, columns):
    """Map canonical feature names to the column names actually in the data."""
    back = {canonical(c): c for c in columns}
    missing = [f for f in features if f not in back]
    if missing:
        raise KeyError(f'not in the data: {missing}')
    return [back[f] for f in features]


def resolve_vocabulary(vocabulary, columns):
    return {k: resolve(v, columns) for k, v in vocabulary.items()}


def coverage(variants, columns):
    """Feature x variant table: which coalition each feature is in ('' = not used, 2+ names = twice)."""
    out = pd.DataFrame('', index=[canonical(c) for c in columns], columns=list(variants))
    for name, (_, voc) in variants.items():
        for concept, feats in voc.items():
            for f in feats:
                out.loc[f, name] = (out.loc[f, name] + ' + ' if out.loc[f, name] else '') + concept
    return out


# ---------------------------------------------------------------------------
# CIU set-up
# ---------------------------------------------------------------------------

class CoalitionEstimator(PerturbationMinMaxEstimator):
    """py-ciu's estimator, but coalitions get at most `max_samples` perturbed rows.

    mode='grid'     : all code combinations if there are <= max_samples, otherwise random
                      combinations + all combinations seen in the training data
    mode='observed' : training tuples within the coalition, plus the original instance
    Single features always use py-ciu's default (all codes / random numbers).
    """

    def __init__(self, predictor, in_minmaxs, nsamples, data, max_samples=5000, mode='grid'):
        super().__init__(predictor, in_minmaxs, nsamples)
        self.data, self.max_samples, self.mode = data, max_samples, mode

    def _generate_samples(self, instance, indices, category_mapping=None):
        category_mapping = category_mapping or {}
        cols = list(self.in_minmaxs.index[indices])
        if len(cols) == 1:
            return super()._generate_samples(instance, indices, category_mapping)

        observed = self.data[cols].drop_duplicates()
        if self.mode == 'observed':
            combos = observed
        else:
            n_codes = prod(len(category_mapping[c]) for c in cols if c in category_mapping)
            if n_codes <= self.max_samples:
                return super()._generate_samples(instance, indices, category_mapping)
            n = max(self.max_samples - len(observed), self.max_samples // 2)
            rand = pd.DataFrame({c: (np.random.choice(category_mapping[c], n) if c in category_mapping
                                     else np.random.uniform(*self.in_minmaxs.loc[c], n)) for c in cols})
            combos = pd.concat([observed, rand], ignore_index=True)
        if len(combos) > self.max_samples:
            combos = combos.sample(self.max_samples, random_state=np.random.randint(1 << 30))
        samples = pd.concat([instance] * len(combos), ignore_index=True)
        samples[cols] = combos.to_numpy(dtype=float)
        return pd.concat([instance, samples], ignore_index=True)


def make_ciu(model, X_train_raw, encoder=None, max_samples=5000, mode='grid', nsamples=100):
    """`ciu_explain.make_ciu` + coded columns under their new names + the capped coalition sampler."""
    ciu = C.make_ciu(model, X_train_raw, encoder, nsamples=nsamples)
    for c in X_train_raw.columns:
        if c not in ciu.category_mapping and canonical(c) in CODEBOOK:
            ciu.category_mapping[c] = sorted(X_train_raw[c].unique())
    ciu.minmax_estimator = CoalitionEstimator(ciu.predictor, ciu.in_minmaxs, nsamples,
                                              X_train_raw.astype(float), max_samples, mode)
    return ciu


def set_mode(ciu, mode, max_samples=None):
    ciu.minmax_estimator.mode = mode
    if max_samples:
        ciu.minmax_estimator.max_samples = max_samples


# ---------------------------------------------------------------------------
# Explanations
# ---------------------------------------------------------------------------

def _instance(row):
    return (row.to_frame().T if isinstance(row, pd.Series) else row).astype(float)


def explain_singles(ciu, row, features=None, seed=0):
    """CIU for single features (all, or only `features`), readable columns added."""
    np.random.seed(seed)
    inst = _instance(row)
    cols = list(inst.columns) if features is None else list(features)
    res = ciu.explain(inst, input_inds=[inst.columns.get_loc(c) for c in cols])
    res['raw_feature'] = cols
    res['label'] = [label(c) for c in cols]
    res['value'] = [decode(c, inst.iloc[0][c]) for c in cols]
    return res.reset_index(drop=True)


def explain_coalitions(ciu, row, vocabulary, concepts=None, seed=0):
    """CIU for every coalition (or only `concepts`) of `vocabulary` ({name: [features]})."""
    np.random.seed(seed)
    inst = _instance(row)
    voc = resolve_vocabulary(vocabulary, inst.columns)
    ciu.vocabulary = voc
    res = ciu.explain_voc(inst, input_concepts=concepts, vocabulary=voc)
    res['concept'] = list(concepts or voc)
    res['members'] = [voc[c] for c in res.concept]
    res['n_features'] = res.members.str.len()
    return res.reset_index(drop=True)


def drill_down(ciu, row, vocabulary, concept, parts=None, concept_res=None, seed=0):
    """What is INSIDE one coalition: CIU of its features (or of sub-coalitions `parts`, names in
    `vocabulary`), with CI relative to the coalition: (ymax - ymin) of the part divided by
    (ymax - ymin) of the whole coalition. CI_rel = 1: this part alone moves the score as much as
    the whole group. CU stays the same (it doesn't depend on the reference range)."""
    if concept_res is None:
        concept_res = explain_coalitions(ciu, row, vocabulary, [concept], seed=seed)
    top = concept_res.set_index('concept').loc[concept]
    if parts is None:
        res = explain_singles(ciu, row, resolve(vocabulary[concept], _instance(row).columns), seed=seed)
        res['concept'] = res.label + ' = ' + res.value
    else:
        res = explain_coalitions(ciu, row, vocabulary, parts, seed=seed)
    # Single-feature probes can leave the observed coalition's range. Preserve
    # their absolute CI but omit the ratio if nesting fails or the parent is flat.
    span = top.ymax - top.ymin
    nested = (res.ymin >= top.ymin) & (res.ymax <= top.ymax)
    res['CI_rel'] = (res.ymax - res.ymin).where(nested) / span if span > 0 else np.nan
    res.attrs.update(parent=concept, parent_CI=top.CI, parent_CU=top.CU)
    return res


def interactions(coal_res, single_res):
    """Coalition CI next to its members' single CIs.
    CI > max single  -> the features matter more together than any one of them alone.
    CI < sum singles -> they overlap (changing one already does most of what the group can)."""
    ci = single_res.set_index('raw_feature').CI
    rows = []
    for _, r in coal_res.iterrows():
        m = ci[r.members]
        rows.append({'coalition': r.concept, 'features': r.n_features, 'CI': r.CI, 'CU': r.CU,
                     'max single CI': m.max(), 'strongest member': label(m.idxmax()), 'sum single CIs': m.sum()})
    return pd.DataFrame(rows).sort_values('CI', ascending=False).round(3)


def summary(results):
    """One long table for all variants: variant, coalition, CI, CU, score range."""
    rows = []
    for name, res in results.items():
        for _, r in res.sort_values('CI', ascending=False).iterrows():
            rows.append({'variant': name, 'coalition': r.concept, 'features': r.n_features,
                         'CI': round(r.CI, 3), 'CU': round(r.CU, 3),
                         'score range': f'{r.ymin:.0%} - {r.ymax:.0%}'})
    return pd.DataFrame(rows).set_index(['variant', 'coalition'])


def coalition_text(res, row, top_k=None, value_len=30):
    """Plain-language explanation from a coalition result."""
    inst = _instance(row)
    stay = float(res.outval.iloc[0])
    lines = [f'Score for staying: {stay:.0%}']
    for _, r in res.sort_values('CI', ascending=False).head(top_k).iterrows():
        lines.append(f'- {r.concept}  (CI {r.CI:.2f}, CU {r.CU:.2f}): {C._cu_text(r.CU)}')
        lines.append(f'    changing this group could move the score between {r.ymin:.0%} and {r.ymax:.0%}')
        vals = ', '.join(f'{label(f)} = {decode(f, inst.iloc[0][f], value_len)}' for f in r.members)
        lines.append(f'    student: {vals}')
    return '\n'.join(lines)


def student_table(row):
    inst = _instance(row)
    return pd.DataFrame({'value': [decode(c, inst.iloc[0][c], 60) for c in inst.columns]},
                        index=[label(c) for c in inst.columns])


# ---------------------------------------------------------------------------
# Data-driven coalitions
# ---------------------------------------------------------------------------

def association(X_raw, bins=8):
    """Feature x feature adjusted mutual information (0 = unrelated, 1 = same information).
    Numbers are cut into quantile bins first; codes are used as they are."""
    from sklearn.metrics import adjusted_mutual_info_score

    disc = pd.DataFrame(index=X_raw.index)
    for c in X_raw.columns:
        coded = canonical(c) in CODEBOOK or c == 'Application order' or X_raw[c].nunique() <= bins
        disc[c] = X_raw[c] if coded else pd.qcut(X_raw[c], bins, labels=False, duplicates='drop')
    cols = list(disc.columns)
    m = pd.DataFrame(1.0, index=cols, columns=cols)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            m.loc[a, b] = m.loc[b, a] = adjusted_mutual_info_score(disc[a], disc[b])
    return m


def data_driven_vocabulary(X_raw, k=6, assoc=None):
    """Hierarchical clustering of the features on 1 - association; k coalitions named after their
    two members with the strongest links inside the group."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    assoc = association(X_raw) if assoc is None else assoc
    dist = (1 - assoc.clip(0, 1)).to_numpy(copy=True)
    np.fill_diagonal(dist, 0)
    groups = fcluster(linkage(squareform(dist, checks=False), 'average'), k, criterion='maxclust')
    voc = {}
    for g in np.unique(groups):
        feats = [canonical(c) for c, gg in zip(assoc.index, groups) if gg == g]
        raw = resolve(feats, X_raw.columns)
        inner = assoc.loc[raw, raw].sum().sort_values(ascending=False)
        names = [label(c).split(' (')[0] for c in inner.index[:2]]
        name = ' + '.join(names) + (f' (+{len(feats) - 2})' if len(feats) > 2 else '')
        voc[name] = feats
    return voc


def plot_association(assoc, title='How much features tell about each other (adjusted mutual information)'):
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    dist = (1 - assoc.clip(0, 1)).to_numpy(copy=True)
    np.fill_diagonal(dist, 0)
    order = leaves_list(linkage(squareform(dist, checks=False), 'average'))
    a = assoc.iloc[order, order]
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(a.where(~np.eye(len(a), dtype=bool)), cmap='viridis', vmin=0, vmax=min(0.5, a.max().max()))
    ax.set_xticks(range(len(a)))
    ax.set_yticks(range(len(a)))
    ax.set_xticklabels([label(c) for c in a.columns], rotation=75, ha='right', fontsize=8)
    ax.set_yticklabels([label(c) for c in a.index], fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.7, label='AMI (capped at 0.5 for contrast)')
    ax.set_title(title)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

_CMAP = plt.get_cmap('RdYlGn')


def _bars(ax, res, ci_col='CI', title=None, xmax=None, name_col='concept', note=True):
    r = res.sort_values(ci_col).reset_index(drop=True)
    y = np.arange(len(r))
    ax.barh(y, r[ci_col], color='#f2f2f2', edgecolor='#888888', height=0.75)
    ax.barh(y, r[ci_col] * r.CU, color=[_CMAP(cu) for cu in r.CU], height=0.45)
    ax.set_yticks(y)
    ax.set_yticklabels(r[name_col], fontsize=9)
    xmax = xmax or max(0.05, r[ci_col].max()) * 1.55
    ax.set_xlim(0, xmax)
    if note:
        for yi, (_, rr) in zip(y, r.iterrows()):
            width = rr[ci_col]
            utility = f'CU {rr.CU:.2f}' if rr.CI > 0 else 'No score change'
            if pd.isna(width):
                width, utility = 0, 'Relative CI unavailable'
            ax.text(width + xmax * 0.01, yi, f'{utility} | {rr.ymin:.0%}-{rr.ymax:.0%}',
                    va='center', fontsize=7.5, color='#444444')
    if title:
        ax.set_title(title, fontsize=10, loc='left')


def plot_coalitions(res, title=None, ci_col='CI', name_col='concept', xlabel=None):
    """Outer bar = CI, inner bar = CI x CU coloured by CU (red = bad combination, green = good).
    The text says CU and the score range the group can reach."""
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(res) + 1.4))
    _bars(ax, res, ci_col, title, name_col=name_col)
    ax.set_xlabel(xlabel or 'CI (grey) and CI x CU (coloured); text: CU | lowest-highest staying score')
    plt.tight_layout()
    plt.show()


def compare_variants(results, title=None, ncols=2):
    """All variants for one student next to each other, same x axis."""
    n = len(results)
    nrows = int(np.ceil(n / ncols))
    height = max(len(r) for r in results.values()) * 0.42 + 1.2
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.5 * ncols, height * nrows), squeeze=False)
    xmax = max(r.CI.max() for r in results.values()) * 1.6
    for ax, (name, res) in zip(axes.flat, results.items()):
        _bars(ax, res, title=name, xmax=xmax)
    for ax in axes.flat[n:]:
        ax.axis('off')
    stay = float(next(iter(results.values())).outval.iloc[0])
    fig.suptitle(title or f'Coalition CIU per variant  (score for staying {stay:.0%})', fontsize=12)
    plt.tight_layout()
    plt.show()


def plot_drill_down(res, title=None):
    t = title or (f"Inside '{res.attrs.get('parent')}'  (coalition CI {res.attrs.get('parent_CI', 0):.2f}, "
                  f"CU {res.attrs.get('parent_CU', 0):.2f})")
    plot_coalitions(res, title=t, ci_col='CI_rel',
                    xlabel='CI relative to the coalition (1 = moves the score as much as the whole group)')


def plot_heatmaps(long, variant, values=('CI', 'CU')):
    """Coalition x student heatmaps for one variant (from a long table with columns
    variant, student, concept, CI, CU)."""
    d = long[long.variant == variant]
    order = d.groupby('concept').CI.mean().sort_values(ascending=False).index   # same rows in every heatmap
    fig, axes = plt.subplots(1, len(values), figsize=(6.5 * len(values), 0.45 * d.concept.nunique() + 2))
    for ax, v in zip(np.atleast_1d(axes), values):
        p = d.pivot(index='concept', columns='student', values=v).loc[order]
        im = ax.imshow(p, cmap='Blues' if v == 'CI' else 'RdYlGn', vmin=0, vmax=1 if v == 'CU' else None,
                       aspect='auto')
        ax.set_xticks(range(p.shape[1]))
        ax.set_xticklabels(p.columns, rotation=30, ha='right', fontsize=8)
        ax.set_yticks(range(p.shape[0]))
        ax.set_yticklabels(p.index, fontsize=9)
        for (i, j), val in np.ndenumerate(p.to_numpy()):
            ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=8)
        ax.set_title(v)
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(variant)
    plt.tight_layout()
    plt.show()
