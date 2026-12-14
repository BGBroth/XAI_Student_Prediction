"""One student: profile, Advisor Brief, why this risk (CIU), what can help (what-if / counterfactuals)
and the next semester (plain-English targets + simulator + goal map)."""
import pandas as pd
import streamlit as st

import charts
import ui
from core import ACTIONABLE, COALITIONS, FIRST_CHOICE, HIDDEN
from wording import (TEXT, advisor_brief, area_label, area_sentence, best_case, card_explanation,
                     compare_sentence, contrast_badge, feature_sentence, impact_badge, label,
                     meeting_notes, progress_sentence, recourse_sentence, risk_label, sem1_summary,
                     traverse_sentence, value)

T = TEXT['student']
PROFILE_AREAS = ['Money', 'Course choice', 'Prior education', 'Age & entry route', 'Study programme']  # what the advisor knows


def show(adv, i, level, area=None):
    top_left, top_right = st.columns([1.2, 2.2])
    with top_left:
        ui.link_button(T['back'].format(risk=risk_label(level)), risk=level, area=area)
    with top_right:
        mode = st.segmented_control(
            T['view_label'], ['simple', 'detailed'], default='simple',
            format_func=lambda m: T['view_simple'] if m == 'simple' else T['view_detailed'],
            key='display_mode', label_visibility='collapsed',
        )
    detailed = mode == 'detailed'
    chart_style = 'influence'
    if detailed:
        chart_style = st.segmented_control(
            T['chart_style_label'], ['influence', 'ciu'], default='influence',
            format_func=lambda s: T['chart_influence'] if s == 'influence' else T['chart_ciu'],
            key='chart_style',
        ) or 'influence'

    row = adv.student(i)
    cur_risk = adv.risk(adv.score(row))
    st.title(T['title'].format(id=i))
    profile(row, cur_risk)

    # Precompute shared summaries for the Advisor Brief and tabs
    coal = adv.coalition_ciu(row).reset_index(drop=True)
    rec = adv.best_interventions(row)
    base_grid = adv.sem1_grid(row)
    base_targets = adv.sem1_targets(base_grid)
    show_brief(i, row, cur_risk, coal, rec, base_targets)

    why, help_, nxt, compare = st.tabs([T['tabs'][k] for k in ('why', 'help', 'next', 'compare')])
    with why:
        show_why(adv, row, i, coal, detailed, chart_style)
    with help_:
        new_row, changed = show_help(adv, row, i, cur_risk, rec, detailed, chart_style)
    with nxt:
        show_next(adv, new_row, changed, cur_risk['score'], detailed, base_grid if not changed else None)
    with compare:
        show_compare(adv, row, i, detailed)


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


def show_brief(i, row, risk, coal, rec, targets):
    """Plain-language 3-bullet Advisor Brief + copyable meeting notes + model caveat."""
    B = T['brief']
    brief = advisor_brief(coal, rec, targets, risk['level'])
    with st.container(key='advisor_brief'):
        st.markdown(f'#### {B["title"]}')
        st.markdown(f'- **{B["why_label"]}:** {brief["why"]}')
        st.markdown(f'- **{B["help_label"]}:** {brief["help"]}')
        st.markdown(f'- **{B["next_label"]}:** {brief["next"]}')
        with st.expander(B['notes_toggle'], expanded=False):
            st.code(meeting_notes(i, row, risk, brief), language=None)
    st.caption(T['caveat'])


# ---- Why this risk? ---------------------------------------------------------------

def _render_chart(names, res, sentences, chart_style, values=None):
    if chart_style == 'ciu':
        st.caption(T['ciu_legend'])
        ui.plot(charts.importance_utility(names, res.CI, res.CU, [sentences[k] for k in res.index], values))
    else:
        ui.plot(charts.influence_chart(names, res.CI, res.CU, res.Cinfl, [sentences[k] for k in res.index], values))


def ciu_block(names, res, sentences, detailed, chart_style, best=None, values=None):
    """Colour-coded significance cards plus progressive-disclosure chart (largest impact first)."""
    order = res.Cinfl.abs().sort_values(ascending=False).index if chart_style == 'influence' else res.CI.sort_values(ascending=False).index
    pos_by_idx = {k: pos for pos, k in enumerate(res.index)}
    cards = []
    for k in order:
        pos = pos_by_idx[k]
        ci, cu = res.loc[k, 'CI'], res.loc[k, 'CU']
        badge, tone = impact_badge(ci, cu)
        cards.append({
            'title': names[pos],
            'badge': badge,
            'tone': tone,
            'value': values[pos] if values is not None else None,
            'body': card_explanation(ci, cu),
            'extra': best[k] if best else '',
        })

    if detailed:
        _render_chart(names, res, sentences, chart_style, values)
        ui.factor_cards(cards)
    else:
        ui.factor_cards(cards)
        with st.expander(T['show_chart'], expanded=False):
            _render_chart(names, res, sentences, chart_style, values)


def show_why(adv, row, i, coal, detailed, chart_style):
    now = adv.risk(adv.score(row))['level']
    sentences = [area_sentence(r) for _, r in coal.iterrows()]
    names = [area_label(a) for a in coal.area]
    best = [best_case(r.CU, adv.risk(r.ymax)['level'], now, ci=r.CI) for _, r in coal.iterrows()]

    act = coal[coal.actionable]
    with st.container(border=True):
        st.subheader(TEXT['containers']['actionable'])
        ciu_block([names[k] for k in act.index], act, {k: sentences[k] for k in act.index},
                  detailed, chart_style, {k: best[k] for k in act.index})
    ctx = coal[~coal.actionable]
    with st.container(border=True):
        st.subheader(TEXT['containers']['context'])
        ciu_block([names[k] for k in ctx.index], ctx, {k: sentences[k] for k in ctx.index},
                  detailed, chart_style)
        if HIDDEN:
            st.caption(T['why']['hidden'])

    # Drill down: an area -> its features -> one feature across all its values
    open_areas = coal[~coal.area.isin(HIDDEN)].sort_values('CI', ascending=False).area
    area = st.pills(T['why']['look_closer'], list(open_areas), format_func=area_label, key=f'area_{i}')
    if not area:
        return
    feats = adv.feature_ciu(row, area).reset_index(drop=True)
    f_sent = {k: feature_sentence(r, row) for k, r in feats.iterrows()}
    f_best = {k: best_case(r.CU, adv.risk(r.ymax)['level'], now, ci=r.CI) for k, r in feats.iterrows()}
    ciu_block([label(f) for f in feats.raw_feature], feats, f_sent, detailed, chart_style,
              f_best if area in ACTIONABLE else None, [value(f, row[f]) for f in feats.raw_feature])

    feature = st.pills(T['why']['see_feature'], list(feats.raw_feature), format_func=label, key=f'feature_{i}_{area}')
    if feature:
        tr = adv.traverse(row, feature)
        st.info(traverse_sentence(tr, label(feature), adv))
        ui.plot(charts.traverse(tr, label(feature), feature in adv.ciu.category_mapping))


# ---- What can help? ---------------------------------------------------------------

def show_help(adv, row, i, cur_risk, rec, detailed, chart_style):
    """Switch what the advisor can act on and see the new risk. Returns the changed student for the next tab."""
    H = T['help']
    tuition_k = f'help_tuition_{i}'
    debt_k = f'help_debt_cleared_{i}'
    schol_k = f'help_schol_{i}'
    first_k = f'help_first_{i}'

    defaults = {
        tuition_k: bool(row['Tuition fees up to date']),
        debt_k: not bool(row['Debtor']),               # positive polarity: ON = debt cleared
        schol_k: bool(row['Scholarship holder']),
        first_k: row['Application order'] == FIRST_CHOICE,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    recommended = rec['improves_band'] or rec['best_overall']

    def _apply_rec():
        # Start from current state, then apply recommended target values
        for k, v in defaults.items():
            st.session_state[k] = v
        if not recommended:
            return
        ch = recommended['changes']
        if 'Tuition fees up to date' in ch:
            st.session_state[tuition_k] = bool(ch['Tuition fees up to date'])
        if 'Debtor' in ch:
            st.session_state[debt_k] = not bool(ch['Debtor'])
        if 'Scholarship holder' in ch:
            st.session_state[schol_k] = bool(ch['Scholarship holder'])
        if 'Application order' in ch:
            st.session_state[first_k] = ch['Application order'] == FIRST_CHOICE

    def _reset():
        for k, v in defaults.items():
            st.session_state[k] = v

    # Automatic recommendation banner (counterfactual recourse)
    with st.container(key='rec_box'):
        rec_col, btn_col = st.columns([3.2, 1.2])
        with rec_col:
            st.markdown(f'**{H["rec_title"]}:** {recourse_sentence(rec)}')
        with btn_col:
            if recommended:
                st.button(H['apply_recommended'], on_click=_apply_rec, key=f'apply_rec_{i}', type='primary', width='stretch')

    st.write(H['intro'])
    cols = st.columns([1, 1, 1, 1, 0.8])
    tuition_on = cols[0].toggle(H['tuition'], key=tuition_k)
    debt_cleared = cols[1].toggle(H['debt_cleared'], key=debt_k)
    schol_on = cols[2].toggle(H['scholarship'], key=schol_k)
    first_on = cols[3].toggle(H['first_choice'], key=first_k)

    own = row['Application order']
    changes = {
        'Tuition fees up to date': int(tuition_on),
        'Debtor': int(not debt_cleared),
        'Scholarship holder': int(schol_on),
        'Application order': FIRST_CHOICE if first_on else (own if own != FIRST_CHOICE else FIRST_CHOICE + 1),
    }
    new_row = adv.with_changes(row, changes)
    changed = any(new_row[f] != row[f] for f in changes)

    if changed:
        cols[4].button(H['reset_switches'], on_click=_reset, key=f'reset_{i}')

    after_risk = adv.risk(adv.score(new_row))
    before, after = st.columns(2)
    with before:
        ui.risk_card(cur_risk, H['now'], key='now')
    with after:
        ui.risk_card(after_risk, H['after'], key='after')

    if changed:
        st.markdown(progress_sentence(cur_risk, after_risk))
        ui.plot(charts.risk_meter(cur_risk['score'], after_risk['score']))
    else:
        st.caption(H['nothing_changed'])
        ui.plot(charts.risk_meter(cur_risk['score']))

    feats = pd.concat([adv.feature_ciu(new_row, a) for a in ACTIONABLE], ignore_index=True)
    ciu_block([label(f) for f in feats.raw_feature], feats,
              {k: feature_sentence(r, new_row) for k, r in feats.iterrows()},
              detailed, chart_style,
              values=[value(f, new_row[f]) for f in feats.raw_feature])
    return new_row, changed


# ---- Next semester ------------------------------------------------------------------

def show_next(adv, row, changed, base_score, detailed, cached_grid=None):
    N = T['next']
    st.write(N['intro'])
    if changed:
        st.caption(N['with_changes'])
    grid = cached_grid if cached_grid is not None else adv.sem1_grid(row)
    if not grid['available']:
        st.info(N['unavailable'])
        return

    targets = adv.sem1_targets(grid)
    peers = adv.similar_peers(row)
    cur_level = adv.risk(adv.score(row))['level']

    # Plain-English study targets + real peer precedent
    with st.container(border=True):
        for line in sem1_summary(targets, peers, cur_level):
            st.markdown(line)

    # Interactive 1st-semester plan simulator (no heatmap reading needed)
    enrolled = int(grid['enrolled'])
    grades = grid['grades']
    default_passed = int(round(min(peers['approved'], enrolled))) if peers['n'] else max(1, enrolled - 1)
    default_grade = float(grades[abs(grades - peers['grade']).argmin()]) if (peers['n'] and peers['grade'] == peers['grade']) else float(grades[len(grades) // 2])

    with st.container(border=True):
        st.markdown(f'**{N["sim_title"]}**')
        c1, c2 = st.columns(2)
        passed = c1.slider(N['sim_subjects'].format(enrolled=enrolled), min_value=1, max_value=enrolled,
                           value=max(1, min(enrolled, default_passed)), key=f'sim_passed_{row.name}_{changed}')
        grade = c2.select_slider(N['sim_grade'], options=[float(g) for g in grades],
                                 value=default_grade, format_func=lambda g: f'{g:.1f}',
                                 key=f'sim_grade_{row.name}_{changed}')
        plan_risk = adv.sem1_check(row, passed, grade, enrolled=enrolled)
        ui.risk_card(plan_risk, N['sim_result'], key='sem1_sim')
        ui.plot(charts.risk_meter(base_score, plan_risk['score'], after_label=TEXT['charts']['meter_plan']))

    # Full 48-cell goal map behind progressive disclosure
    with st.expander(N['show_grid'].format(rows=len(grades), cols=len(grid['approved'])), expanded=detailed):
        ui.plot(charts.goal_map(grid, peers))


# ---- Compare ------------------------------------------------------------------------

def show_compare(adv, row, i, detailed):
    """Contrastive CIU: in which areas is this student better / worse off than another student?"""
    C = T['compare']
    st.write(C['intro'])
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
    st.markdown(C['summary'].format(a=i, b=j, area=area_label(comp.area[comp.contrast.abs().idxmax()])))
    m = max(0.1, comp.contrast.abs().max() * 1.15)      # one scale for the areas and the drill-down
    contrast_block([area_label(x) for x in comp.area], comp.contrast, i, j, m, detailed)

    open_areas = [x for x in comp.area if x not in HIDDEN]
    area = st.pills(C['look_closer'], open_areas, format_func=area_label, key=f'cmp_area_{i}_{j}')
    if area:
        feats = adv.compare(row, other, area)
        contrast_block([f'{label(f)} ({value(f, row[f])} vs {value(f, other[f])})' for f in feats.raw_feature],
                       feats.contrast, i, j, m, detailed)


def contrast_block(names, contrast, a, b, m, detailed):
    """Colour-coded contrast cards plus progressive-disclosure chart (biggest difference first)."""
    cards = []
    for k in contrast.abs().sort_values(ascending=False).index:
        badge, tone = contrast_badge(contrast[k])
        cards.append({
            'title': names[k],
            'badge': badge,
            'tone': tone,
            'body': compare_sentence(names[k], contrast[k], a, b),
        })
    if detailed:
        ui.plot(charts.contrast(names, contrast, b, m))
        ui.factor_cards(cards)
    else:
        ui.factor_cards(cards)
        with st.expander(T['compare']['show_chart'], expanded=False):
            ui.plot(charts.contrast(names, contrast, b, m))
