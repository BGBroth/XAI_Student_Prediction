"""One student: profile, why this risk (SHAP and CIU), what can help (what-if) and the next semester (goal map)."""
import pandas as pd
import streamlit as st

import charts
import ui
from core import ACTIONABLE, COALITIONS, FIRST_CHOICE, HIDDEN, MONEY_FEATURES
from wording import (TEXT, area_explanation, area_label, area_sentence, area_story, best_case, check_question,
                     compare_records, compare_sentence, discussion, feature_sentence, grid_summary, highlights,
                     label, response_explanation, risk_label, scenario_result, signed_points, value)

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
    # Give the existing bars a numeric text alternative without changing their scale.
    ranges = {k: T['why']['range'].format(low=100 * r.ymin, score=100 * (r.ymin + r.CI * r.CU),
                                        high=100 * r.ymax) for k, r in res.iterrows()}
    hover = [f'{sentences[k]}<br>{ranges[k]}' for k in res.index]
    ui.plot(charts.importance_utility(names, res.CI, res.CU, hover, values))
    with st.expander(T['why']['ranges']):
        for k in res.CI.sort_values(ascending=False).index:
            st.markdown(f'- {sentences[k]} {ranges[k]}.' + (f' {best[k]}' if best else ''))


def show_shap(row, i, score, reference, terms):
    S = T['shap']
    points = (100 * terms).sort_values(key=abs, ascending=False)
    st.markdown(S['summary'].format(id=i, reference=100 * reference, net=points.sum(), score=100 * score))
    st.caption(S['bands'])
    st.caption(S['reference'])
    show_all = st.checkbox(S['all'].format(count=len(points)), key=f'shap_all_{i}')
    shown = points if show_all else points.head(6)
    # Test positions are reset indices, so decode the profile directly, never by CSV index.
    ui.plot(charts.shap_contributions([label(f) for f in shown.index],
                                      [value(f, row[f]) for f in shown.index], shown.to_numpy()))
    rest = points.iloc[len(shown):]
    if not rest.empty:
        st.caption(S['rest'].format(count=len(rest), net=rest.sum(),
                                    positive=rest[rest > 0].sum(), negative=rest[rest < 0].sum()))
    st.caption(S['limits'])


def show_area(row, i, score, result, feats, reference, terms, lead):
    """Keep the field evidence with its tested range. Offer the calculations on request."""
    t = T['area']
    members = terms.reindex(result.members)
    if result.area != lead:
        if result.area == 'Personal background':
            st.caption(t['sensitive'])
        elif result.CI >= 0.01 and members.notna().all():
            st.markdown(highlights(row, members))
        st.markdown(area_story(result, members))
    st.caption(t['scale'].format(low=100 * result.ymin, score=100 * score, high=100 * result.ymax))
    with st.expander(t['inspect']):
        st.markdown(t['heading'].format(area=area_label(result.area), id=i,
                                        reference=100 * reference, score=100 * score))
        st.markdown(area_explanation(result, members))
        if pd.notna(result.Cinfl):
            st.caption(t['influence'].format(influence=signed_points(result.Cinfl)))
        if members.notna().all():
            flat = set(feats.loc[feats.CI == 0, 'raw_feature'])
            st.markdown(t['fields'])
            for f, term in members.sort_values(key=abs, ascending=False).items():
                note = t['unchanged'] if f in flat else ''
                st.markdown(f'- {label(f)} ({value(f, row[f])}) **{signed_points(term)}** {note}')
        st.caption(t['limit'])


def show_why(adv, row, i):
    score = adv.score(row)
    now = adv.risk(score)['level']
    coal = adv.coalition_ciu(row).reset_index(drop=True)
    reference, terms = adv.recorded_shap(i)
    # Start with the area containing the largest individual contribution.
    lead_field = terms.abs().idxmax()
    lead = next(r for r in coal.itertuples() if lead_field in r.members)
    why = T['why']
    st.markdown(f"**{why['heading']}**")
    st.markdown(highlights(row, terms, COALITIONS['Personal background']))
    st.markdown(f"**{area_label(lead.area)}** · {area_story(lead, terms.reindex(lead.members))}")
    st.markdown(why['check'].format(question=check_question(row)))
    st.caption(why['low_limit' if now == 'low' else 'limit'])
    if st.checkbox(T['shap']['title'], key=f'shap_{i}'):
        with st.container(border=True):
            show_shap(row, i, score, reference, terms)

    st.markdown(f"**{why['explore']}**")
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
    show_area(row, i, score, coal.loc[coal.area == area].iloc[0], feats, reference, terms, lead.area)
    f_sent = {k: feature_sentence(r, row) for k, r in feats.iterrows()}
    f_best = {k: best_case(r.CI, r.CU, adv.risk(r.ymax)['level'], now) for k, r in feats.iterrows()}
    st.caption(T['why']['detail'])
    ciu_block([label(f) for f in feats.raw_feature], feats, f_sent,
              f_best if area in ACTIONABLE else None, [value(f, row[f]) for f in feats.raw_feature])

    feature = st.pills(T['why']['see_feature'], list(feats.raw_feature), format_func=label, key=f'feature_{i}_{area}')
    if feature:
        if feats.loc[feats.raw_feature == feature, 'CI'].iloc[0] == 0:
            st.caption(TEXT['ciu']['sentence']['flat'].format(name=label(feature)))
        tr = adv.traverse(row, feature)
        categorical = feature in adv.ciu.category_mapping
        if not categorical:
            st.caption(T['why']['grid'])
        ui.plot(charts.traverse(tr, label(feature), categorical))


# ---- What can help? ---------------------------------------------------------------

def show_response(adv, row, alternative, edited, before, after, areas):
    """Explain the recorded-to-scenario difference without changing the discussion topic."""
    t = T['response']
    delta = after - before
    if abs(delta) < 0.01:
        order = areas.loc['Course choice']
        if (edited == order.members and 0 < order.CI < 0.01
                and adv.risk(order.ymin)['level'] == adv.risk(order.ymax)['level']):
            st.write(t['narrow'])
        return

    result = adv.scenario_breakdown(row, alternative, edited, before, after)
    if result is None:
        return
    terms, singles = result
    money = areas.loc['Money']
    explanation = response_explanation(terms, singles, edited, alternative, delta, money)
    if not explanation:
        return
    st.write(explanation)
    with st.expander(t['inspect']):
        st.markdown(t['intro'].format(delta=signed_points(delta)))
        lines = terms.loc[edited].rename(index=label)
        lines.loc[t['unchanged']] = terms.drop(edited).sum()
        for name, recorded, scenario, shift in lines.itertuples():
            st.markdown(t['line'].format(name=name, before=signed_points(recorded),
                                         after=signed_points(scenario), shift=signed_points(shift)))
        st.caption(t['note'])
        if all(f in money.members for f in edited):
            st.write(t['money'].format(shift=signed_points(terms.loc[money.members, 'shift'].sum())))
            st.caption(t['range'].format(low=100 * money.ymin, high=100 * money.ymax))
        if singles:
            tests = ', '.join(f'{label(f)} {signed_points(v)}' for f, v in singles.items())
            st.write(t['singles'].format(tests=tests, total=signed_points(sum(singles.values())),
                                         delta=signed_points(delta)))


def show_help(adv, row, i):
    """Compare hypothetical inputs and pass the scenario on to the next tab."""
    t = T['help']
    _, terms = adv.recorded_shap(i)
    areas = adv.coalition_ciu(row).set_index('area')
    facts, question, checks = discussion(row, terms, areas)
    st.markdown(t['record'].format(facts=facts))
    st.markdown(question)
    st.write(t['intro'])
    cols = st.columns(len(MONEY_FEATURES) + 1)
    changes = {f: int(col.toggle(label(f), value=bool(row[f]), key=f'{f}_{i}')) for col, f in zip(cols, MONEY_FEATURES)}
    # Off restores the recorded code, or uses 2 if the recorded code was 1.
    own = row['Application order']
    off = own if own != FIRST_CHOICE else FIRST_CHOICE + 1
    first = cols[-1].toggle(T['help']['first_choice'].format(off=off), value=own == FIRST_CHOICE, key=f'first_{i}')
    changes['Application order'] = FIRST_CHOICE if first else off
    new_row = adv.with_changes(row, changes)
    edited = [f for f in changes if row[f] != new_row[f]]
    changed = ' · '.join(f'{label(f)} ({value(f, row[f])} → {value(f, new_row[f])})' for f in edited)
    recorded, scenario = adv.risk(adv.score(row)), adv.risk(adv.score(new_row))
    notes = []
    if changed:
        st.markdown(t['changes'].format(changes=changed))
        if len(edited) > 1:
            notes.append(t['joint'])
        st.markdown(scenario_result(recorded, scenario))
        st.caption(t['scores'].format(before=100 * recorded['score'], after=100 * scenario['score']))
        show_response(adv, row, new_row, edited, recorded['score'], scenario['score'], areas)
    else:
        hint = t['test_entry'].format(fields=' · '.join(map(label, checks))) if checks else ''
        st.caption(f"{t['nothing_changed']} {hint}")
    if 'Application order' in edited:
        notes.append(t['history'])
    if 'Scholarship holder' in edited:
        notes.append(t['eligibility'])
    if 'Debtor' in edited or 'Tuition fees up to date' in edited:
        notes.append(t['verify'])
    st.caption(' '.join([*notes, t['limit']]))
    before, after = st.columns(2)
    with before:
        ui.risk_card(recorded, t['now'], key='now')
    with after:
        ui.risk_card(scenario, t['after'], key='after')

    st.markdown(f"**{t['explore']}**")
    st.caption(t['bars'])
    feats = pd.concat([adv.feature_ciu(new_row, a) for a in ACTIONABLE], ignore_index=True)
    ciu_block([label(f) for f in feats.raw_feature], feats,
              {k: feature_sentence(r, new_row) for k, r in feats.iterrows()},
              values=[value(f, new_row[f]) for f in feats.raw_feature])
    return new_row, changed


# ---- Next semester ------------------------------------------------------------------

def show_next(adv, row, changed):
    t = T['next']
    st.write(t['intro'])
    st.caption(t['with_changes'].format(changes=changed) if changed else t['recorded'])
    grid = adv.sem1_grid(row)
    if not grid['available']:
        st.info(t['unavailable'])
        return
    zones = charts.goal_zones(grid['scores'])
    st.markdown(grid_summary([b for k, b in enumerate(charts.RISKS) if k in zones]))
    peers = adv.similar_peers(row)
    ui.plot(charts.goal_map(grid, peers))
    if peers['n'] and pd.notna(peers['grade']):
        with st.expander(t['ring']):
            st.write(t['peers'].format(n=peers['n'], passes=peers['approved'],
                                       grade=peers['grade'], load=grid['enrolled']))


# ---- Compare ------------------------------------------------------------------------

def show_compare(adv, row, i):
    """Compare relative score positions for the two recorded profiles."""
    C = T['compare']
    st.write(C['question'])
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
    st.write(compare_records(row, other))
    st.caption(C['limit'])

    a, b = st.columns(2)
    with a:
        ui.risk_card(adv.risk(adv.score(row)), C['card'].format(id=i), key='cmp_a')
    with b:
        other_risk = adv.risk(adv.score(other))
        ui.risk_card(other_risk, C['card'].format(id=j), key='cmp_b')
        ui.link_button(C['open'].format(id=j), risk=other_risk['level'], student=j)

    comp = adv.compare(row, other)
    largest = comp.contrast.abs().max()
    st.markdown(f"**{C['explore'].format(a=i, b=j)}**")
    st.caption(C['chart'].format(a=i, b=j))
    with st.expander(C['details']):
        st.write(C['intro'].format(a=i))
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
    with st.expander(T['compare']['words']):
        for k in contrast.abs().sort_values(ascending=False).index:
            st.markdown(f'- {compare_sentence(names[k], contrast[k], a, b)}')
