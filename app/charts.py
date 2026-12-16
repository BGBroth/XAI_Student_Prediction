"""Plotly charts of the advisor app. They take the tables from core.py and return a figure.

Colours: red / amber / green always mean bad / in between / good: risk levels, how good the
student's situation is (CIU utility) and comparisons. Everything else is blue or grey.
"""
import numpy as np
import plotly.graph_objects as go
from plotly.colors import sample_colorscale

from src.advisor import STAY_BANDS
from wording import TEXT, is_negligible, level, risk_label

T = TEXT['charts']
UTILITY = ['unfavourable', 'average', 'favourable']
RISKS = ['high', 'medium', 'low']

RED, AMBER, GREEN = '#dc3c3d', '#fbb315', '#0aac23'
RISK_COLOR = {'high': RED, 'medium': AMBER, 'low': GREEN}
ZONE_TINT = {'high': '#fbe1e1', 'medium': '#fdf0cf', 'low': '#d9f2dc'}   # light versions for backgrounds
BLUE, BLUE_LIGHT, TEXT_INK = '#2563eb', '#93b4f5', '#1e293b'
TRACK, TRACK_LINE = '#f1f4f8', '#d5dce5'                                 # neutral importance bar
UTILITY_SCALE = [[0, RED], [0.5, AMBER], [1, GREEN]]                      # utility 0 (worst) .. 1 (best), as in CIU

# Outlook (model score) axis: show the risk zones instead of numbers
ZONE_TICKS = dict(tickvals=[0.175, 0.5, 0.825], ticktext=[risk_label(r) for r in RISKS], range=[0, 1])


def _layout(fig, height, **kw):
    fig.update_layout(height=height, template='plotly_white', margin=dict(l=10, r=10, t=10, b=10),
                      font=dict(color=TEXT_INK, size=13), showlegend=False,
                      hoverlabel=dict(bgcolor='white', font_size=13))
    fig.update_layout(**kw)
    return fig


def _utility(cu):
    return level(cu, TEXT['ciu']['thresholds']['utility'], UTILITY)


def _zones(fig, axis='y'):
    """Light red / amber / green background bands for the risk zones of the outlook axis."""
    for risk, lo, hi in zip(RISKS, STAY_BANDS, STAY_BANDS[1:]):
        band = dict(y0=lo, y1=hi, x0=0, x1=1, xref='paper') if axis == 'y' else dict(x0=lo, x1=hi, y0=0, y1=1, yref='paper')
        fig.add_shape(type='rect', fillcolor=ZONE_TINT[risk], line_width=0, layer='below', **band)


# ---- cohort -------------------------------------------------------------------

def risk_bar(level, count, largest):
    """One bar for one risk group. Each group gets its own chart (one per column), all on the same
    scale (0..largest), so the bars line up with the cards and buttons below them."""
    fig = go.Figure(go.Bar(x=[''], y=[count], width=0.5, marker_color=RISK_COLOR[level], marker_cornerradius=4,
                           text=[count], textposition='outside', textfont=dict(size=22, color=TEXT_INK),
                           hoverinfo='skip'))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, range=[0, largest * 1.25])
    return _layout(fig, 220, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')


# ---- CIU ----------------------------------------------------------------------

NEUTRAL_BAR = '#cbd5e1'


def importance_utility(names, ci, cu, sentences, values=None):
    """CIU bars: neutral grey bar = how much it can change the outlook (importance), coloured part =
    how much of that the student already has (importance x utility). Only the coloured part has a
    colour, on a scale by utility: red = holds back, yellow = average, green = helps.
    values: the student's value per bar (features only), written at the end of the bar."""
    ci, cu = np.asarray(ci, dtype=float), np.asarray(cu, dtype=float)
    order = np.argsort(ci)                       # largest on top
    names, ci, cu, sentences = np.asarray(names)[order], ci[order], cu[order], np.asarray(sentences)[order]
    words = [T['utility']['negligible'] if is_negligible(i) else T['utility'][_utility(u)]
             for i, u in zip(ci, cu)]
    labels = words if values is None else [f'<b>{v}</b> · {w}' for v, w in zip(np.asarray(values)[order], words)]
    hover = [s.replace('**', '') for s in sentences]
    colors = [NEUTRAL_BAR if is_negligible(i) else c
              for i, c in zip(ci, sample_colorscale(UTILITY_SCALE, np.clip(cu, 0, 1)))]
    fig = go.Figure([
        go.Bar(y=names, x=ci, orientation='h', marker_color=TRACK, marker_line=dict(color=TRACK_LINE, width=1),
               width=0.7, hovertext=hover, hoverinfo='text', text=labels, textposition='outside',
               textfont=dict(color=TEXT_INK), cliponaxis=False),
        # at least a thin sliver, so 'worst value' (utility 0) still shows its colour
        go.Bar(y=names, x=np.maximum(ci * cu, 0.006), orientation='h', marker_color=colors, width=0.4,
               hovertext=hover, hoverinfo='text'),
    ])
    # Same scale in every CIU chart (importance is 0..1), so bars can be compared across charts
    fig.update_xaxes(title=T['importance_axis'], showticklabels=False, range=[0, 1])
    fig.update_yaxes(tickfont=dict(size=14), automargin=False)   # fixed label width: bars start at the same x
    return _layout(fig, 70 + 46 * len(names), barmode='overlay', margin=dict(l=240, r=220, t=10, b=10))


def influence_chart(names, ci, cu, cinfl, sentences, values=None, scale=None):
    """Intuitive diverging bar chart: left (red) = increases dropout risk, right (green) = decreases it.
    Longer red bar = bigger problem; negligible effects are muted grey."""
    ci = np.asarray(ci, dtype=float)
    cu = np.asarray(cu, dtype=float)
    cinfl = np.asarray(cinfl, dtype=float)
    eff = np.where([is_negligible(i) for i in ci], 0.0, cinfl)
    order = np.argsort(np.abs(eff))              # biggest impact on top
    names, ci, cu, eff = np.asarray(names)[order], ci[order], cu[order], eff[order]
    sentences = np.asarray(sentences)[order]
    vals = None if values is None else np.asarray(values)[order]

    colors = [NEUTRAL_BAR if is_negligible(i) else (RED if e < -0.005 else GREEN if e > 0.005 else AMBER)
              for i, e in zip(ci, eff)]
    words = [T['utility']['negligible'] if is_negligible(i) else T['utility'][_utility(u)]
             for i, u in zip(ci, cu)]
    labels = words if vals is None else [f'<b>{v}</b> · {w}' for v, w in zip(vals, words)]
    hover = [s.replace('**', '') for s in sentences]

    m = scale or max(0.22, float(np.max(np.abs(eff))) * 1.35)
    fig = go.Figure(go.Bar(
        y=names, x=eff, orientation='h', width=0.55,
        marker_color=colors, marker_cornerradius=4,
        text=labels, textposition='outside', cliponaxis=False,
        textfont=dict(color=TEXT_INK, size=12),
        hovertext=hover, hoverinfo='text',
    ))
    fig.add_vline(x=0, line_color='#94a3b8', line_width=1.5)
    fig.add_annotation(x=-m, y=1.08, yref='paper', text=T['influence_left'], showarrow=False,
                       xanchor='left', font=dict(color=RED, size=12))
    fig.add_annotation(x=m, y=1.08, yref='paper', text=T['influence_right'], showarrow=False,
                       xanchor='right', font=dict(color=GREEN, size=12))
    fig.update_xaxes(range=[-m * 1.25, m * 1.25], showticklabels=False, zeroline=False)
    fig.update_yaxes(tickfont=dict(size=14), automargin=True)
    return _layout(fig, 86 + 44 * len(names), margin=dict(l=10, r=10, t=34, b=10))


def risk_meter(before_score, after_score=None, after_label=None):
    """Horizontal risk strip (High | Medium | Low) showing current position and optional shift."""
    fig = go.Figure()
    _zones(fig, axis='x')
    y0 = 0.5

    if after_score is not None and abs(after_score - before_score) >= 0.005:
        fig.add_trace(go.Scatter(
            x=[before_score, after_score], y=[y0, y0], mode='lines',
            line=dict(color=BLUE, width=4), hoverinfo='skip', showlegend=False,
        ))

    fig.add_trace(go.Scatter(
        x=[before_score], y=[y0], mode='markers+text',
        marker=dict(size=16, color='white', line=dict(color=TEXT_INK, width=3)),
        text=[T['meter_now']], textposition='top center', textfont=dict(size=12, color=TEXT_INK),
        hoverinfo='skip', showlegend=False,
    ))

    if after_score is not None and abs(after_score - before_score) >= 0.005:
        lbl = after_label or T['meter_after']
        # Avoid label collision when markers are close
        pos = 'bottom center' if abs(after_score - before_score) < 0.16 else 'top center'
        fig.add_trace(go.Scatter(
            x=[after_score], y=[y0], mode='markers+text',
            marker=dict(size=16, symbol='diamond', color=BLUE, line=dict(color='white', width=2)),
            text=[lbl], textposition=pos, textfont=dict(size=12, color=BLUE),
            hoverinfo='skip', showlegend=False,
        ))

    fig.update_xaxes(**ZONE_TICKS, showgrid=False, zeroline=False)
    fig.update_yaxes(visible=False, range=[0, 1])
    return _layout(fig, 96, margin=dict(l=10, r=10, t=14, b=24))


def traverse(tr, feature_label, categorical):
    """Outlook for every value of one feature (core.Advisor.traverse), the student's value highlighted."""
    me = tr[tr.is_student]
    if categorical:                              # one horizontal bar per value
        tr = tr.sort_values('score')
        y_labels = [f'{lbl}{T["current_suffix"]}' if cur else lbl
                    for lbl, cur in zip(tr.label, tr.is_student)]
        fig = go.Figure(go.Bar(y=y_labels, x=tr.score, orientation='h', width=0.6,
                               marker_color=[BLUE if s else BLUE_LIGHT for s in tr.is_student],
                               hovertemplate='%{y}<extra></extra>'))
        _zones(fig, axis='x')
        fig.update_xaxes(title=T['outlook_axis'], **ZONE_TICKS)
        fig.update_yaxes(type='category')        # the values name themselves, the feature is named above
        height = 90 + 28 * len(tr)
    else:                                        # a line over the range of values
        fig = go.Figure([
            go.Scatter(x=tr.value, y=tr.score, mode='lines', line=dict(color=BLUE, width=2), hoverinfo='skip'),
            go.Scatter(x=me.value, y=me.score, mode='markers+text', marker=dict(color=BLUE, size=12, line=dict(color='white', width=2)),
                       text=[T['this_student']], textposition='top center', hovertemplate='%{x}<extra></extra>'),
        ])
        _zones(fig, axis='y')
        fig.update_xaxes(title=feature_label)
        fig.update_yaxes(title=T['outlook_axis'], **ZONE_TICKS)
        height = 320
    return _layout(fig, height)


def contrast(names, values, m):
    """Contrastive CIU of this student vs the other student: right = this student is better off,
    left = worse off. m = half the x range; the area chart and its drill-down use the same m, so bars compare."""
    order = np.argsort(np.abs(values))
    names, values = np.asarray(names)[order], np.asarray(values)[order]
    fig = go.Figure(go.Bar(y=names, x=values, orientation='h', width=0.5,
                           marker_color=[GREEN if v > 0 else RED for v in values], hoverinfo='skip'))
    fig.add_vline(x=0, line_color='#94a3b8', line_width=1)
    for x, key, anchor in [(-m, 'worse', 'left'), (m, 'better', 'right')]:
        fig.add_annotation(x=x, y=1.02, yref='paper', text=T['compare'][key], showarrow=False,
                           xanchor=anchor, font=dict(color='#64748b'))
    fig.update_xaxes(range=[-m, m], showticklabels=False, zeroline=False)
    fig.update_yaxes(tickfont=dict(size=14))
    return _layout(fig, 90 + 46 * len(names), margin=dict(l=10, r=10, t=30, b=10))


def icon_grid(dropped):
    """100 students as a 10x10 grid of dots: the first `dropped` (red) dropped out, the rest (green)
    stayed. Filled row by row from the top, so the split is easy to see. The dots are shapes in data
    units, so they scale with the chart and never overlap."""
    dropped = int(dropped)
    fig = go.Figure()
    for k in range(100):
        x, y = k % 10, 9 - k // 10
        fig.add_shape(type='circle', x0=x - 0.4, x1=x + 0.4, y0=y - 0.4, y1=y + 0.4, line_width=0,
                      fillcolor=RED if k < dropped else GREEN)
    for name, color in [(T['icons']['dropped'].format(n=dropped), RED),
                        (T['icons']['stayed'].format(n=100 - dropped), GREEN)]:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', name=name, showlegend=True,
                                 marker=dict(size=12, color=color)))
    # square grid: keep the ranges and shrink the plot area instead (constrain='domain')
    fig.update_xaxes(visible=False, range=[-0.5, 9.5], fixedrange=True, constrain='domain')
    fig.update_yaxes(visible=False, range=[-0.5, 9.5], fixedrange=True, constrain='domain', scaleanchor='x')
    return _layout(fig, 290, showlegend=True, margin=dict(l=0, r=0, t=0, b=0), hovermode=False,
                   plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                   legend=dict(orientation='h', x=0.5, xanchor='center', y=-0.02, yanchor='top'))


# ---- next semester (Stage 2) --------------------------------------------------------

def goal_map(grid, peers=None):
    """Risk zone after the 1st semester for every plan: subjects passed (x) by average grade (y)."""
    scores, approved, grades, enrolled = grid['scores'], grid['approved'], grid['grades'], grid['enrolled']
    zone = np.digitize(scores, STAY_BANDS[1:-1])            # 0 high, 1 medium, 2 low
    names = [risk_label(r) for r in RISKS]
    hover = [[T['plan_hover'].format(approved=a, enrolled=enrolled, grade=g, level=names[zone[i, j]])
              for j, a in enumerate(approved)] for i, g in enumerate(grades)]
    colorscale = [[0, ZONE_TINT['high']], [0.33, ZONE_TINT['high']], [0.33, ZONE_TINT['medium']],
                  [0.66, ZONE_TINT['medium']], [0.66, ZONE_TINT['low']], [1, ZONE_TINT['low']]]
    xs = [f'{a} / {enrolled}' for a in approved]
    fig = go.Figure(go.Heatmap(z=zone, x=xs, y=grades, zmin=0, zmax=2,
                               colorscale=colorscale, showscale=False, xgap=2, ygap=2,
                               hovertext=hover, hoverinfo='text'))
    # zone names inside the cells, so the colour never carries the meaning alone
    fig.add_trace(go.Scatter(x=xs * len(grades), y=np.repeat(grades, len(approved)), mode='text', hoverinfo='skip',
                             showlegend=False,
                             text=[names[z].split()[0] for z in zone.ravel()],
                             textfont=dict(size=10, color='#475569')))
    if peers and peers['n'] and not np.isnan(peers['grade']):
        fig.add_trace(go.Scatter(x=[f'{int(round(min(peers["approved"], enrolled)))} / {enrolled}'], y=[peers['grade']],
                                 mode='markers', name=T['peers'], showlegend=True,
                                 marker=dict(size=16, color='white', line=dict(color=BLUE, width=3)),
                                 hovertemplate=T['peers'] + '<extra></extra>'))
    fig.update_xaxes(title=T['subjects_axis'], type='category')
    fig.update_yaxes(title=T['grade_axis'], dtick=1)
    return _layout(fig, 140 + 26 * len(grades), showlegend=True, margin=dict(l=10, r=10, t=40, b=10),
                   legend=dict(orientation='h', x=0, y=1.02, yanchor='bottom'))
