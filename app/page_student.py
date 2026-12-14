"""One student: profile, why this risk (CIU), what can help (what-if) and the next semester (goal map)."""
import pandas as pd
import streamlit as st

import charts
import ui
from core import ACTIONABLE, COALITIONS, FIRST_CHOICE, HIDDEN, MONEY_FEATURES
from wording import (TEXT, area_label, area_sentence, best_case, compare_sentence, feature_sentence, label,
                     risk_label, value)

T = TEXT['student']
PROFILE_AREAS = ['Money', 'Course choice', 'Prior education', 'Age & entry route', 'Study programme']  # what the advisor knows


def show(adv, i, level, area=None):
    ui.link_button(T['back'].format(risk=risk_label(level)), risk=level, area=area)
    row = adv.student(i)
    st.title(T['title'].format(id=i))
    profile(row, adv.risk(adv.score(row)))

    why, help_, nxt, compare = st.tabs([T['tabs'][k] for k in ('why', 'help', 'next', 'compare')])
    with why:
        show_why(adv, row, i)
    with help_:
        new_row, changed = show_help(adv, row, i)
    with nxt:
        show_next(adv, new_row, changed)
    with compare:
        show_compare(adv, row, i)


def profile(row, risk):
    """Risk on the left, then what the advisor knows about the student, grouped like the CIU areas."""
    cols = st.columns([1.3] + [1] * len(PROFILE_AREAS))
    with cols[0]:
        ui.risk_card(risk, '', key='header')
    for col, area in zip(cols[1:], PROFILE_AREAS):
        with col.container(border=True, height='stretch'):
            st.markdown(f'**{area_label(area)}**')
            for f in COALITIONS[area]:
                st.caption(f'{label(f)}: **{value(f, row[f])}**')


# ---- Why this risk? ---------------------------------------------------------------

def ciu_block(names, res, sentences, best=None, values=None):
    """CIU chart and the same information as sentences (largest score range first).
    sentences / best: {row index of res: text}; values: the student's value per row (features only)"""
    ui.plot(charts.importance_utility(names, res.CI, res.CU, [sentences[k] for k in res.index], values))
    order = res.CI.sort_values(ascending=False).index
    for k in order:
        st.markdown(f'- {sentences[k]}' + (f' {best[k]}' if best else ''))


def show_why(adv, row, i):
    now = adv.risk(adv.score(row))['level']
    coal = adv.coalition_ciu(row).reset_index(drop=True)
    sentences = [area_sentence(r) for _, r in coal.iterrows()]
    names = [area_label(a) for a in coal.area]
    best = [best_case(r.CI, r.CU, adv.risk(r.ymax)['level'], now) for _, r in coal.iterrows()]

    st.caption(T['why']['intro'])
    act = coal[coal.actionable]
    with st.container(border=True):
        st.subheader(TEXT['containers']['actionable'])
        ciu_block([names[k] for k in act.index], act, {k: sentences[k] for k in act.index},
                  {k: best[k] for k in act.index})
    ctx = coal[~coal.actionable]
    with st.container(border=True):
        st.subheader(TEXT['containers']['context'])
        ciu_block([names[k] for k in ctx.index], ctx, {k: sentences[k] for k in ctx.index})
        if HIDDEN:
            st.caption(T['why']['hidden'])

    # Drill down: an area -> its features -> one feature across all its values
    open_areas = coal[~coal.area.isin(HIDDEN)].sort_values('CI', ascending=False).area
    area = st.pills(T['why']['look_closer'], list(open_areas), format_func=area_label, key=f'area_{i}')
    if not area:
        return
    feats = adv.feature_ciu(row, area).reset_index(drop=True)
    f_sent = {k: feature_sentence(r, row) for k, r in feats.iterrows()}
    f_best = {k: best_case(r.CI, r.CU, adv.risk(r.ymax)['level'], now) for k, r in feats.iterrows()}
    st.caption(T['why']['detail'])
    ciu_block([label(f) for f in feats.raw_feature], feats, f_sent,
              f_best if area in ACTIONABLE else None, [value(f, row[f]) for f in feats.raw_feature])

    feature = st.pills(T['why']['see_feature'], list(feats.raw_feature), format_func=label, key=f'feature_{i}_{area}')
    if feature:
        tr = adv.traverse(row, feature)
        categorical = feature in adv.ciu.category_mapping
        if not categorical:
            st.caption(T['why']['grid'])
        ui.plot(charts.traverse(tr, label(feature), categorical))


# ---- What can help? ---------------------------------------------------------------

def show_help(adv, row, i):
    """Compare hypothetical inputs and pass the scenario on to the next tab."""
    st.write(T['help']['intro'])
    cols = st.columns(len(MONEY_FEATURES) + 1)
    changes = {f: int(col.toggle(label(f), value=bool(row[f]), key=f'{f}_{i}')) for col, f in zip(cols, MONEY_FEATURES)}
    # Off restores the recorded code, or uses 2 if the recorded code was 1.
    own = row['Application order']
    off = own if own != FIRST_CHOICE else FIRST_CHOICE + 1
    first = cols[-1].toggle(T['help']['first_choice'].format(off=off), value=own == FIRST_CHOICE, key=f'first_{i}')
    changes['Application order'] = FIRST_CHOICE if first else off
    new_row = adv.with_changes(row, changes)
    changed = any(new_row[f] != row[f] for f in changes)

    before, after = st.columns(2)
    with before:
        ui.risk_card(adv.risk(adv.score(row)), T['help']['now'], key='now')
    with after:
        ui.risk_card(adv.risk(adv.score(new_row)), T['help']['after'], key='after')

    if not changed:
        st.caption(T['help']['nothing_changed'])
    feats = pd.concat([adv.feature_ciu(new_row, a) for a in ACTIONABLE], ignore_index=True)
    ciu_block([label(f) for f in feats.raw_feature], feats,
              {k: feature_sentence(r, new_row) for k, r in feats.iterrows()},
              values=[value(f, new_row[f]) for f in feats.raw_feature])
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


# ---- Compare ------------------------------------------------------------------------

def show_compare(adv, row, i):
    """Compare relative score positions for the two recorded profiles."""
    C = T['compare']
    st.write(C['intro'].format(a=i))
    left, right = st.columns([1, 2])
    level = left.segmented_control(C['group'], charts.RISKS, default='low', format_func=risk_label, key=f'cmp_level_{i}')
    if not level:
        return
    raw = adv.raw_test_1b
    j = right.selectbox(C['student'], list(adv.similar_students(row, level)), key=f'cmp_{i}_{level}',
                        format_func=lambda j: C['option'].format(
                            id=j, course=value('Course', raw.at[j, 'Course']), age=raw.at[j, 'Age at enrollment'],
                            grade=raw.at[j, 'Admission grade']))
    st.caption(C['sorted'])
    other = adv.student(j)

    a, b = st.columns(2)
    with a:
        ui.risk_card(adv.risk(adv.score(row)), C['card'].format(id=i), key='cmp_a')
    with b:
        other_risk = adv.risk(adv.score(other))
        ui.risk_card(other_risk, C['card'].format(id=j), key='cmp_b')
        ui.link_button(C['open'].format(id=j), risk=other_risk['level'], student=j)

    comp = adv.compare(row, other)
    largest = comp.contrast.abs().max()
    if largest > 0:
        st.markdown(C['summary'].format(a=i, b=j, area=area_label(comp.area[comp.contrast.abs().idxmax()])))
    else:
        st.markdown(C['no_difference'])
    area_chart = st.container()

    open_areas = [x for x in comp.area if x not in HIDDEN]
    area = st.pills(C['look_closer'], open_areas, format_func=area_label, key=f'cmp_area_{i}_{j}')
    feats = adv.compare(row, other, area) if area else None
    # Keep a shared axis even if a single-feature contrast exceeds every area contrast.
    m = max(0.1, largest * 1.15, feats.contrast.abs().max() * 1.15 if area else 0)
    with area_chart:
        contrast_block([area_label(x) for x in comp.area], comp.contrast, i, j, m)
    if area:
        contrast_block([f'{label(f)} ({value(f, row[f])} vs {value(f, other[f])})' for f in feats.raw_feature],
                       feats.contrast, i, j, m)


def contrast_block(names, contrast, a, b, m):
    """Contrast chart and the same as sentences, biggest difference first."""
    ui.plot(charts.contrast(names, contrast, b, m))
    for k in contrast.abs().sort_values(ascending=False).index:
        st.markdown(f'- {compare_sentence(names[k], contrast[k], a, b)}')
