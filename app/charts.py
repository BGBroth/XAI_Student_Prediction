"""Plotly charts of the advisor app. They take the tables from core.py and return a figure.

Red to green means higher to lower dropout risk, or lower to higher relative score position.
"""
import numpy as np
import plotly.graph_objects as go

from src.advisor import STAY_BANDS
from wording import TEXT, position, risk_label

T = TEXT['charts']
RISKS = ['high', 'medium', 'low']

RED, AMBER, GREEN = '#dc3c3d', '#fbb315', '#0aac23'
RISK_COLOR = {'high': RED, 'medium': AMBER, 'low': GREEN}
ZONE_TINT = {'high': '#fbe1e1', 'medium': '#fdf0cf', 'low': '#d9f2dc'}   # light versions for backgrounds
BLUE, BLUE_LIGHT, TEXT_INK = '#2563eb', '#93b4f5', '#1e293b'
TRACK, TRACK_LINE = '#f1f4f8', '#d5dce5'                                 # neutral importance bar
UTILITY_COLOR = {'flat': TRACK, 'lower': RED, 'middle': AMBER, 'upper': GREEN}

# Outlook (model score) axis: show the risk zones instead of numbers
ZONE_TICKS = dict(tickvals=[0.175, 0.5, 0.825], ticktext=[risk_label(r) for r in RISKS], range=[0, 1])


def _layout(fig, height, **kw):
    fig.update_layout(height=height, template='plotly_white', margin=dict(l=10, r=10, t=10, b=10),
                      font=dict(color=TEXT_INK, size=13), showlegend=False,
                      hoverlabel=dict(bgcolor='white', font_size=13))
    fig.update_layout(**kw)
    return fig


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


def shap_contributions(names, values, points):
    """Signed score points, largest absolute contribution first."""
    labels = [f'<b>{name}</b><br>{v}' for name, v in zip(names, values)]
    extent = max(abs(points)) * 1.35 or 1
    fig = go.Figure(go.Bar(
        y=labels, x=points, orientation='h', width=0.55,
        marker_color=[GREEN if p > 0 else RED if p < 0 else TRACK for p in points],
        text=[f'{p:+.2f}' if abs(p) >= 0.005 or p == 0 else f'{p:+.2g}' for p in points],
        textposition='outside', textfont=dict(color=TEXT_INK), cliponaxis=False,
        hovertemplate='%{y}<br>%{x:+.4f}<extra></extra>'))
    fig.update_yaxes(autorange='reversed', automargin=True)
    fig.update_xaxes(range=[-extent, extent], zerolinecolor=TEXT_INK, title=T['shap_axis'])
    return _layout(fig, 52 * len(points) + 80)


# ---- CIU ----------------------------------------------------------------------

def importance_utility(names, ci, cu, sentences, values=None):
    """Grey = tested score span. Fill = score minus minimum, coloured by relative position.
    values: the student's value per bar (features only), written at the end of the bar."""
    ci, cu = np.asarray(ci, dtype=float), np.asarray(cu, dtype=float)
    order = np.argsort(ci)                       # largest on top
    names, ci, cu, sentences = np.asarray(names)[order], ci[order], cu[order], np.asarray(sentences)[order]
    positions = [position(c, u) for c, u in zip(ci, cu)]
    words = [T['utility'][p] for p in positions]
    labels = words if values is None else [f'<b>{v}</b> · {w}' for v, w in zip(np.asarray(values)[order], words)]
    hover = [s.replace('**', '') for s in sentences]
    fig = go.Figure([
        go.Bar(y=names, x=ci, orientation='h', marker_color=TRACK, marker_line=dict(color=TRACK_LINE, width=1),
               width=0.7, hovertext=hover, hoverinfo='text', text=labels, textposition='outside',
               textfont=dict(color=TEXT_INK), cliponaxis=False),
        go.Bar(y=names, x=ci * cu, orientation='h', marker_color=[UTILITY_COLOR[p] for p in positions], width=0.4,
               hovertext=hover, hoverinfo='text'),
    ])
    # Same scale in every CIU chart (importance is 0..1), so bars can be compared across charts
    fig.update_xaxes(title=T['importance_axis'], showticklabels=False, range=[0, 1])
    fig.update_yaxes(tickfont=dict(size=14), automargin=False)   # fixed label width: bars start at the same x
    return _layout(fig, 70 + 46 * len(names), barmode='overlay', margin=dict(l=240, r=220, t=10, b=10))


def traverse(tr, feature_label, categorical):
    """Outlook for every value of one feature (core.Advisor.traverse), the student's value highlighted."""
    me = tr[tr.is_student]
    if categorical:                              # one horizontal bar per value
        tr = tr.sort_values('score')
        fig = go.Figure(go.Bar(y=tr.label, x=tr.score, orientation='h', width=0.6,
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


def contrast(names, values, b, m):
    """Contrastive CIU: right = higher relative position, left = lower.
    m = half the x range; the area chart and its drill-down use the same m, so bars compare."""
    order = np.argsort(np.nan_to_num(np.abs(values)))
    names, values = np.asarray(names)[order], np.asarray(values)[order]
    fig = go.Figure(go.Bar(y=names, x=values, orientation='h', width=0.5,
                           marker_color=[GREEN if v > 0 else RED if v < 0 else TRACK for v in values], hoverinfo='skip'))
    fig.add_vline(x=0, line_color='#94a3b8', line_width=1)
    for x, key, anchor in [(-m, 'lower', 'left'), (m, 'higher', 'right')]:
        fig.add_annotation(x=x, y=1.02, yref='paper', text=T['compare'][key].format(b=b), showarrow=False,
                           xanchor=anchor, font=dict(color='#64748b'))
    fig.update_xaxes(range=[-m, m], showticklabels=False, zeroline=False)
    fig.update_yaxes(tickfont=dict(size=14))
    return _layout(fig, 90 + 46 * len(names), margin=dict(l=10, r=10, t=30, b=10))


# ---- next semester (Stage 2) --------------------------------------------------------

def goal_zones(scores):
    """Shared by the map and its text summary, including both inclusive cutoffs."""
    return np.digitize(scores, STAY_BANDS[1:-1], right=True)


def goal_map(grid, peers=None):
    """Risk zone after the 1st semester for every plan: subjects passed (x) by average grade (y)."""
    scores, approved, grades, enrolled = grid['scores'], grid['approved'], grid['grades'], grid['enrolled']
    zone = goal_zones(scores)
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
