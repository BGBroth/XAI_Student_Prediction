"""One student: profile, why this risk (CIU), what can help (what-if) and the next semester (goal map)."""
import streamlit as st

import charts
import ui
from core import COALITIONS, HIDDEN, MONEY_FEATURES
from wording import (TEXT, area_label, area_sentence, best_case, feature_sentence, label, risk_label,
                     value)

T = TEXT['student']
PROFILE_AREAS = ['Money', 'Prior education', 'Age & entry route', 'Study programme']   # what the advisor knows


def show(adv, i, level, area=None):
    ui.link_button(T['back'].format(risk=risk_label(level)), risk=level, area=area)
    row = adv.student(i)
    st.title(T['title'].format(id=i))
    profile(row, adv.risk(adv.score(row)))

    why, help_, nxt = st.tabs([T['tabs']['why'], T['tabs']['help'], T['tabs']['next']])
    with why:
        show_why(adv, row, i)
    with help_:
        new_row, changed = show_help(adv, row, i)
    with nxt:
        show_next(adv, new_row, changed)


def profile(row, risk):
    """Risk on the left, then what the advisor knows about the student, grouped like the CIU areas."""
    cols = st.columns([1.3, 1, 1, 1, 1])
    with cols[0]:
        ui.risk_card(risk, '', key='header')
    for col, area in zip(cols[1:], PROFILE_AREAS):
        with col.container(border=True, height='stretch'):
            st.markdown(f'**{area_label(area)}**')
            for f in COALITIONS[area]:
                st.caption(f'{label(f)}: **{value(f, row[f])}**')


# ---- Why this risk? ---------------------------------------------------------------

def ciu_block(names, res, sentences, best=None):
    """CIU chart and the same information as sentences (largest influence first).
    sentences / best: {row index of res: text}"""
    ui.plot(charts.importance_utility(names, res.CI, res.CU, [sentences[k] for k in res.index]))
    order = res.CI.sort_values(ascending=False).index
    for k in order:
        st.markdown(f'- {sentences[k]}' + (f' {best[k]}' if best else ''))


def show_why(adv, row, i):
    coal = adv.coalition_ciu(row).reset_index(drop=True)
    sentences = [area_sentence(r) for _, r in coal.iterrows()]
    names = [area_label(a) for a in coal.area]
    best = [best_case(r.CU, adv.risk(r.ymax)['level']) for _, r in coal.iterrows()]

    act = coal[coal.actionable]
    with st.container(border=True):
        st.subheader(TEXT['containers']['actionable'])
        ciu_block([names[k] for k in act.index], act, {k: sentences[k] for k in act.index},
                  {k: best[k] for k in act.index})
    ctx = coal[~coal.actionable]
    with st.container(border=True):
        st.subheader(TEXT['containers']['context'])
        ciu_block([names[k] for k in ctx.index], ctx, {k: sentences[k] for k in ctx.index})
        st.caption(T['why']['hidden'])

    # Drill down: an area -> its features -> one feature across all its values
    open_areas = coal[~coal.area.isin(HIDDEN)].sort_values('CI', ascending=False).area
    area = st.pills(T['why']['look_closer'], list(open_areas), format_func=area_label, key=f'area_{i}')
    if not area:
        return
    feats = adv.feature_ciu(row, area).reset_index(drop=True)
    f_sent = {k: feature_sentence(r, row) for k, r in feats.iterrows()}
    f_best = {k: best_case(r.CU, adv.risk(r.ymax)['level']) for k, r in feats.iterrows()}
    ciu_block([label(f) for f in feats.raw_feature], feats, f_sent,
              f_best if area in coal[coal.actionable].area.values else None)

    feature = st.pills(T['why']['see_feature'], list(feats.raw_feature), format_func=label, key=f'feature_{i}_{area}')
    if feature:
        tr = adv.traverse(row, feature)
        ui.plot(charts.traverse(tr, label(feature), feature in adv.ciu.category_mapping))


# ---- What can help? ---------------------------------------------------------------

def show_help(adv, row, i):
    """Switch the money features and see the new risk. Returns the changed student for the next tab."""
    st.write(T['help']['intro'])
    changes = {}
    for col, f in zip(st.columns(len(MONEY_FEATURES)), MONEY_FEATURES):
        changes[f] = int(col.toggle(label(f), value=bool(row[f]), key=f'{f}_{i}'))
    new_row = adv.with_changes(row, changes)
    changed = any(new_row[f] != row[f] for f in MONEY_FEATURES)

    before, after = st.columns(2)
    with before:
        ui.risk_card(adv.risk(adv.score(row)), T['help']['now'], key='now')
    with after:
        ui.risk_card(adv.risk(adv.score(new_row)), T['help']['after'], key='after')

    if not changed:
        st.caption(T['help']['nothing_changed'])
        return new_row, changed
    feats = adv.feature_ciu(new_row, 'Money').reset_index(drop=True)
    ciu_block([label(f) for f in feats.raw_feature], feats,
              {k: feature_sentence(r, new_row) for k, r in feats.iterrows()})
    return new_row, changed


# ---- Next semester ------------------------------------------------------------------

def show_next(adv, row, changed):
    st.write(T['next']['intro'])
    if changed:
        st.caption(T['next']['with_changes'])
    grid = adv.sem1_grid(row)
    if not grid['available']:
        st.info(T['next']['unavailable'])
        return
    ui.plot(charts.goal_map(grid, adv.similar_peers(row)))
