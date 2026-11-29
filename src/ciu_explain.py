"""Contextual Importance and Utility (CIU) for the stage models, readable for a school advisor.

CIU (Främling, py-ciu) answers two questions per feature, for one student:
  CI  (contextual importance): how much can the output change if ONLY this feature
      changes, over all its possible values?  ((ymax - ymin) / (output range))
  CU  (contextual utility): how good is the student's CURRENT value within that
      range?  ((y - ymin) / (ymax - ymin)), 0 = worst possible value, 1 = best.

We explain the score for STAYING (= 1 - dropout risk score). Then "utility" means
what it says: CU near 1 = this value works in the student's favour.

One-hot: CIU works on the ORIGINAL features. The predictor we give CIU one-hot
encodes the perturbed rows before calling the model. So when CIU varies 'Course',
it tries the 17 real courses instead of 17 independent 0/1 columns (most
combinations of those would be impossible students).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ciu import CIU

from .advisor import ADVISOR_ACTIONS, decode, label
from .codebook import CODEBOOK
from .train_stages import apply_onehot, load_data, stage_features

STAYS, DROPS = 0, 1
OUT_NAMES = ['Score for staying', 'Dropout risk score']

# Columns with a fixed set of values: CIU tries exactly these values instead of
# random numbers in between (codes, yes/no flags, choice order 0-9).
DISCRETE_FEATURES = list(CODEBOOK) + ['Application order']
# Codes without an order: their colour in the beeswarm would be meaningless.
NOMINAL_FEATURES = [c for c, codes in CODEBOOK.items() if len(codes) > 2]


def raw_stage_rows(X, stage):
    """Original rows (no one-hot) of the students in X, only the columns of `stage`."""
    X_all, _ = load_data()
    return X_all.loc[X.index, stage_features(stage, X_all)]


def make_ciu(model, X_train_raw, encoder=None, nsamples=100, random_state=0):
    """CIU object for a (possibly one-hot) stage model, working on the original features.

    X_train_raw : original training rows (from `raw_stage_rows(X_train, stage)`),
                  used for the value range of every feature.
    encoder     : the OneHotEncoder returned by get_stage_model_and_testset(..., return_encoder=True),
                  or None for a model trained on the plain codes.
    """
    np.random.seed(random_state)  # CIU samples numeric features randomly
    cache = {}  # CIU predicts the unchanged student once per feature; do it only once

    def predictor(X):
        X = pd.DataFrame(X, columns=X_train_raw.columns)
        key = tuple(X.iloc[0]) if len(X) == 1 else None
        if key is not None and key in cache:
            return cache[key]
        out = model.predict_proba(apply_onehot(X, encoder) if encoder is not None else X)
        if key is not None:
            cache.clear()
            cache[key] = out
        return out

    categories = {c: sorted(X_train_raw[c].unique()) for c in X_train_raw.columns if c in DISCRETE_FEATURES}
    return CIU(predictor, OUT_NAMES, data=X_train_raw.astype(float), category_mapping=categories,
               output_inds=STAYS, nsamples=nsamples)


def explain(ciu, row):
    """CIU result for one student (one row of the original data), with readable columns added."""
    instance = row.to_frame().T.astype(float) if isinstance(row, pd.Series) else row.astype(float)
    res = ciu.explain(instance)
    res['raw_feature'] = [f for f in instance.columns]
    res['label'] = [label(f) for f in instance.columns]
    res['value'] = [decode(f, v) for f, v in zip(instance.columns, instance.iloc[0])]
    return res


def _explain_chunk(ciu, rows, seed):
    np.random.seed(seed)
    out = []
    for idx, row in rows.iterrows():
        r = explain(ciu, row)
        r['student'] = idx
        out.append(r)
    return out


def explain_many(ciu, X_raw, n=None, random_state=0, n_jobs=-1):
    """CIU for many students (long table: one row per student and feature).

    n      : explain only a random sample of n students
    n_jobs : parallel worker processes (-1 = all CPU cores). About 1 s per student per core.
    """
    from joblib import Parallel, delayed, cpu_count

    if n is not None and n < len(X_raw):
        X_raw = X_raw.sample(n, random_state=random_state)
    workers = cpu_count() if n_jobs == -1 else n_jobs
    chunks = np.array_split(np.arange(len(X_raw)), max(1, min(workers, len(X_raw))))
    parts = Parallel(n_jobs=n_jobs)(delayed(_explain_chunk)(ciu, X_raw.iloc[c], random_state + k)
                                    for k, c in enumerate(chunks))
    many = pd.concat([r for part in parts for r in part], ignore_index=True)

    # Colour for the beeswarm: feature value scaled to 0..1
    mins, maxs = X_raw.min(), X_raw.max()
    vals = np.array([X_raw.at[s, f] for s, f in zip(many.student, many.raw_feature)], dtype=float)
    lo, hi = mins[many.raw_feature].to_numpy(), maxs[many.raw_feature].to_numpy()
    norm = (vals - lo) / np.where(hi > lo, hi - lo, 1)
    # Codes without an order (Course, ...): use the code's position in the sorted list of codes
    # (1st of 17 courses -> 0, 17th -> 1), so every code gets its own colour. The raw code
    # numbers would squeeze most codes together (e.g. courses 33 and 171 vs 9000+).
    nominal = many.raw_feature.isin(NOMINAL_FEATURES).to_numpy()
    for f in many.raw_feature[nominal].unique():
        codes = np.array(ciu.category_mapping.get(f, sorted(X_raw[f].unique())), dtype=float)
        m = (many.raw_feature == f).to_numpy()
        norm[m] = np.searchsorted(codes, vals[m]) / max(len(codes) - 1, 1)
    many['norm_value'] = norm
    many['nominal'] = nominal
    return many


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _swarm_offsets(x, width=0.38, nbins=60):
    """Vertical offsets so that dots with similar x values spread out (simple beeswarm)."""
    x = np.asarray(x, dtype=float)
    offsets = np.zeros(len(x))
    if len(x) == 0 or np.ptp(x) == 0:
        return (np.random.rand(len(x)) - 0.5) * width
    bins = np.floor((x - x.min()) / np.ptp(x) * (nbins - 1)).astype(int)
    for b in np.unique(bins):
        idx = np.where(bins == b)[0]
        k = np.arange(len(idx))
        offsets[idx] = np.where(k % 2 == 0, 1, -1) * ((k + 1) // 2)
    peak = np.abs(offsets).max()
    return offsets / peak * width if peak > 0 else offsets


def plot_beeswarm(many, value='CI', max_display=12, order=None):
    """Beeswarm of CI, CU or Cinfl over many students. Features sorted by mean CI.
    Colour = feature value: blue low, red high for ordered features. Codes without an order
    (Course, Application mode, ...) use a separate colour scale (viridis): each code gets its
    own colour by its position in the sorted code list. Same colour = same code, but
    'yellow' is not 'more' than 'purple'."""
    order = order or list(many.groupby('label').CI.mean().sort_values(ascending=False).index[:max_display])
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(order) + 1.5))
    cmap, cmap_codes = plt.get_cmap('coolwarm'), plt.get_cmap('viridis')
    sc = sc_codes = None
    for y, feat in enumerate(reversed(order)):
        d = many[many.label == feat]
        ys = y + _swarm_offsets(d[value])
        nominal = d.nominal.to_numpy() if 'nominal' in d else np.zeros(len(d), bool)
        if nominal.any():
            sc_codes = ax.scatter(d[value][nominal], ys[nominal], s=10, c=d.norm_value[nominal].astype(float),
                                  cmap=cmap_codes, vmin=0, vmax=1, alpha=0.8, linewidths=0)
        if (~nominal).any():
            sc = ax.scatter(d[value][~nominal], ys[~nominal], s=10, c=d.norm_value[~nominal].astype(float),
                            cmap=cmap, vmin=0, vmax=1, alpha=0.8, linewidths=0)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(list(reversed(order)))
    ax.axhline(-0.6, color='white')
    xlabel = {'CI': 'Contextual importance (CI): how much this feature alone can change the score',
              'CU': 'Contextual utility (CU): 0 = worst possible value for the student, 1 = best',
              'Cinfl': 'Contextual influence: CI x (CU - 0.5)'}
    ax.set_xlabel(xlabel.get(value, value))
    if value == 'CU':
        ax.axvline(0.5, color='grey', lw=0.8, ls='--')
        ax.set_xlim(-0.03, 1.03)
    elif value == 'Cinfl':
        ax.axvline(0, color='grey', lw=0.8)
    # colour bars side by side on the right
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    divider = make_axes_locatable(ax)
    for mappable, ticks, name in ((sc, ['low', 'high'], 'Feature value'),
                                  (sc_codes, ['first', 'last'], 'Code (no order)')):
        if mappable is None:
            continue
        cbar = fig.colorbar(mappable, cax=divider.append_axes('right', size='2.5%', pad=0.55))
        cbar.set_ticks([0, 1])
        cbar.set_ticklabels(ticks)
        cbar.set_label(name, labelpad=-12)
    ax.set_title(f'{value} for {many.student.nunique()} test students')
    plt.tight_layout()
    plt.show()


def plot_student(ciu, res, top=10, title=None):
    """CIU bar plot: outer bar = CI, inner coloured bar = CI x CU (red = bad value, green = good value)."""
    r = res.sort_values('CI', ascending=False).head(top).iloc[::-1].copy()  # most important at the top
    r['feature'] = [f'{lab} = {val}' for lab, val in zip(r.label, r.value)]
    # sort=None: we sort ourselves (py-ciu 0.5.0.1 fails in 'combined' mode when it sorts)
    ciu.plot_ciu(r, plot_mode='overlap', CImax=max(0.5, r.CI.max() * 1.1),
                 figsize=(8, 0.45 * len(r) + 1.5), main=title)
    plt.xlabel('CI (white bar) and CI x CU (coloured bar)')
    plt.tight_layout()
    plt.show()


def _cu_text(cu):
    if cu < 0.25:
        return 'among the WORST possible values for this student'
    if cu < 0.5:
        return 'a below-average value'
    if cu < 0.75:
        return 'an above-average value'
    return 'among the BEST possible values'


def student_text(res, top_k=4, y=None):
    """Plain-language CIU explanation. Includes CIU's 'what-if' range: the best score this
    feature alone could reach (ymax), which tells an advisor where a change would help most."""
    stay = float(res.outval.iloc[0])
    lines = [f'Score for staying: {stay:.0%}  (dropout risk score {1 - stay:.0%})', '',
             'Most important features for this student (highest CI first):']
    for _, r in res.sort_values('CI', ascending=False).head(top_k).iterrows():
        lines.append(f'  - {r.label} = {r.value}: importance CI={r.CI:.2f}; this is {_cu_text(r.CU)} (CU={r.CU:.2f})')
        if r.ymax - stay > 0.05:
            action = ADVISOR_ACTIONS.get(r.raw_feature)
            hint = f'  -> advisor: {action}' if action else ''
            lines.append(f'      changing only this could raise the staying score to {r.ymax:.0%}{hint}')
    if y is not None:
        lines += ['', f'What actually happened: {"dropped out" if y == 1 else "did not drop out"}']
    return '\n'.join(lines)


def _axis_values(ciu, feature, n):
    if feature in ciu.category_mapping:
        return np.array(ciu.category_mapping[feature], dtype=float)
    data = ciu.data[feature]
    return np.linspace(data.quantile(0.01), data.quantile(0.99), n)


def plot_traverse(ciu, row, feature, n=60, output=STAYS, max_label=22):
    """Traverse ONE feature for one student: the score for every possible value of `feature`,
    all other features kept fixed. This is exactly what CIU computes for that feature:
    the lowest and highest point are ymin / ymax, the student's own value gives y.
    Numbers: a line over the 1-99 % range of the training data. Codes: one bar per code.
    """
    instance = (row.to_frame().T if isinstance(row, pd.Series) else row).astype(float)
    cat = feature in ciu.category_mapping
    xs = _axis_values(ciu, feature, n)
    grid = pd.concat([instance] * len(xs), ignore_index=True)
    grid[feature] = xs
    z = ciu.predictor(grid)[:, output]
    y0 = ciu.predictor(instance)[0, output]
    x0 = instance[feature].iloc[0]

    # Same CI/CU formulas as CIU (output range of the probability = 0..1)
    ymin, ymax = min(z.min(), y0), max(z.max(), y0)
    ci = ymax - ymin
    cu = (y0 - ymin) / ci if ci > 0 else 0.5

    cmap = plt.get_cmap('RdYlGn' if output == STAYS else 'RdYlGn_r')
    fig, ax = plt.subplots(figsize=(max(7, 0.45 * len(xs) + 2) if cat else 8, 4.5))
    if cat:
        pos = np.arange(len(xs))
        norm = plt.Normalize(ymin, ymax if ymax > ymin else ymin + 1e-6)
        mine = np.isclose(xs, x0)
        ax.bar(pos, z, color=[cmap(norm(v)) for v in z], edgecolor=np.where(mine, 'black', 'none'),
               linewidth=2)
        ax.set_xticks(pos)
        ax.set_xticklabels([decode(feature, v, max_len=max_label) + (' (student)' if m else '')
                            for v, m in zip(xs, mine)], rotation=60, ha='right', fontsize=8)
    else:
        ax.plot(xs, z, color='#333333', lw=2)
        ax.scatter([x0], [y0], color='red', s=80, zorder=5, label=f'student: {decode(feature, x0)}')
        ax.legend(loc='best')
    # Reference lines with labels on the right; merge labels that would overlap
    close = 0.03 * (ymax - ymin + 0.1)
    top = f'ymax {ymax:.0%}' + (' = student' if abs(y0 - ymax) < close else '')
    bottom = f'ymin {ymin:.0%}' + (' = student' if abs(y0 - ymin) < close else '')
    for yv, text, colour, ls in ((ymax, top, 'green', '--'), (ymin, bottom, 'red', '--')):
        ax.axhline(yv, color=colour, ls=ls, lw=1)
        ax.text(1.01, yv, text, transform=ax.get_yaxis_transform(), va='center', color=colour)
    if abs(y0 - ymax) >= close and abs(y0 - ymin) >= close:
        ax.axhline(y0, color='grey', ls=':', lw=1)
        ax.text(1.01, y0, f'student {y0:.0%}', transform=ax.get_yaxis_transform(), va='center', color='grey')
    ax.set_xlabel(label(feature))
    ax.set_ylabel(OUT_NAMES[output])
    ax.set_ylim(max(0, ymin - 0.1), min(1, ymax + 0.1))
    ax.set_title(f'Traversing {label(feature)}, all other features fixed\n'
                 f'CI = {ci:.2f}, CU = {cu:.2f}')
    plt.tight_layout()
    plt.show()


def plot_3d(ciu, row, f1, f2, n=30, output=STAYS, azim=-60, elev=25, max_label=16):
    """Score as a function of two features for one student, all other features kept fixed.

    Like CIU.plot_3D, but:
      - number x number: a surface over the 1-99 % range of the training data
      - code x number:   one line per code value (a surface would invent slopes
                         *between* courses, which mean nothing)
      - code x code:     3D bars
    Colours are scaled to the plotted values. Red dot / red bar = the student.
    """
    instance = (row.to_frame().T if isinstance(row, pd.Series) else row).astype(float)
    cat1, cat2 = f1 in ciu.category_mapping, f2 in ciu.category_mapping
    xs, ys = _axis_values(ciu, f1, n), _axis_values(ciu, f2, n)
    gx, gy = np.meshgrid(xs, ys)
    grid = pd.concat([instance] * gx.size, ignore_index=True)
    grid[f1], grid[f2] = gx.ravel(), gy.ravel()
    z = ciu.predictor(grid)[:, output].reshape(gx.shape)   # z[j, i] = score at xs[i], ys[j]
    y0 = ciu.predictor(instance)[0, output]

    # Code features are plotted at positions 0, 1, 2, ... so the axis isn't stretched by the code numbers
    px = np.arange(len(xs)) if cat1 else xs
    py = np.arange(len(ys)) if cat2 else ys
    x0 = px[int(np.argmin(np.abs(xs - instance[f1].iloc[0])))] if cat1 else instance[f1].iloc[0]
    y0pos = py[int(np.argmin(np.abs(ys - instance[f2].iloc[0])))] if cat2 else instance[f2].iloc[0]

    lo, hi = float(z.min()), float(z.max())
    norm = plt.Normalize(lo, hi if hi > lo else lo + 1e-6)
    cmap = plt.get_cmap('RdYlGn' if output == STAYS else 'RdYlGn_r')

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection='3d')
    if not cat1 and not cat2:
        PX, PY = np.meshgrid(px, py)
        ax.plot_surface(PX, PY, z, cmap=cmap, norm=norm, alpha=0.85, linewidth=0.2, edgecolor='grey')
        ax.scatter(x0, y0pos, y0, color='red', s=80, depthshade=False, zorder=10)
    elif cat1 and cat2:
        dx = dy = 0.7
        for j, yv in enumerate(py):
            for i, xv in enumerate(px):
                mine = (xv == x0) and (yv == y0pos)
                ax.bar3d(xv - dx / 2, yv - dy / 2, lo, dx, dy, z[j, i] - lo + 1e-6, shade=True,
                         color='red' if mine else cmap(norm(z[j, i])), alpha=0.9)
    else:
        # one line per code value along the numeric axis
        if cat1:
            for i, xv in enumerate(px):
                ax.plot(np.full(len(py), xv), py, z[:, i], color=cmap(norm(z[:, i].mean())), lw=2.5)
        else:
            for j, yv in enumerate(py):
                ax.plot(px, np.full(len(px), yv), z[j, :], color=cmap(norm(z[j, :].mean())), lw=2.5)
        ax.scatter(x0, y0pos, y0, color='red', s=80, depthshade=False, zorder=10)

    for axis, f, vals, p, cat in ((ax.xaxis, f1, xs, px, cat1), (ax.yaxis, f2, ys, py, cat2)):
        if cat:
            axis.set_ticks(p)
            axis.set_ticklabels([decode(f, v, max_len=max_label) for v in vals], fontsize=7)
    ax.set_xlabel(label(f1), labelpad=14)
    ax.set_ylabel(label(f2), labelpad=14)
    ax.set_zlabel(OUT_NAMES[output])
    ax.set_zlim(max(0, lo - 0.05), min(1, hi + 0.05))
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(f'{OUT_NAMES[output]}: {y0:.0%} for this student (marked red)')
    plt.tight_layout()
    plt.show()
