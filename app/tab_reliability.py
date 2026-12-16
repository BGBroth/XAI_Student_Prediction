"""Student page, tab 'How sure is the model?': how often the model's risk level came true for test
students, and the most similar test student whose real outcome went the other way (contrastive CIU).
In its own file so that work on the other tabs in page_student.py does not collide with it."""
import streamlit as st

import charts
import ui
from core import HIDDEN
from wording import (TEXT, area_label, band_sentence, compare_sentence, contrast_badge, group_sentences,
                     label, mistake_summary, out_of_100, value)

R = TEXT['student']['reliability']


def show(adv, row, i, detailed):
    """How often the model's risk level came true: for the whole risk level, for students with the
    same main driver, and the most similar test student whose real outcome went the other way."""
    risk = adv.risk(adv.score(row))
    level = risk['level']
    st.write(R['intro'])

    # 1. The whole risk level, out of 100 students
    with st.container(border=True):
        st.subheader(R['band_title'])
        grid, text = st.columns([1, 1.6], vertical_alignment='center')
        with grid:
            ui.plot(charts.icon_grid(out_of_100(risk['dropout_rate'])))
        text.markdown(f'##### {band_sentence(level, risk["dropout_rate"])}')

    # 2. Students of the same risk level with the same main driver
    with st.container(border=True):
        st.subheader(R['group_title'])
        sentence, verdict, tone = group_sentences(adv.group_reliability(i, level), level, risk['dropout_rate'])
        if sentence:
            st.markdown(sentence)
        {'warning': st.warning, 'info': st.info}.get(tone, st.markdown)(verdict)

    # 3. The most similar test student the model got wrong (medium: a similar one who stayed)
    with st.container(border=True):
        st.subheader(R['question'])
        mistakes = adv.known_mistakes(i, level)
        if mistakes.empty:
            st.caption(R['none'])
            return
        pos_key = f'mistake_pos_{i}'
        pos = st.session_state.get(pos_key, 0) % len(mistakes)
        other = adv.student(mistakes.index[pos])
        st.markdown(R[f'intro_{level}'])

        a, b = st.columns(2)
        with a:
            ui.risk_card(risk, R['this_card'], key='rel_a')
        with b:
            other_risk = adv.risk(adv.score(other))
            ui.risk_card(other_risk, R['other_card'], key='rel_b')
            st.markdown(R['outcome'].format(outcome=R['dropped' if level == 'low' else 'stayed']))
        step, where = st.columns([1, 2], vertical_alignment='center')
        step.button(R['another'], key=f'mistake_next_{i}',
                    on_click=lambda: st.session_state.update({pos_key: pos + 1}))
        where.caption(R['position'].format(k=pos + 1, n=len(mistakes)))

        comp = adv.compare(row, other)
        st.markdown(mistake_summary(comp, level))
        st.caption(R['caution'])
        m = max(0.1, comp.contrast.abs().max() * 1.15)      # one scale for the areas and the drill-down
        contrast_block([area_label(x) for x in comp.area], comp.contrast, m, detailed)

        open_areas = [x for x in comp.area if x not in HIDDEN]
        area = st.pills(R['look_closer'], open_areas, format_func=area_label, key=f'rel_area_{i}_{pos}')
        if area:
            feats = adv.compare(row, other, area)
            contrast_block([f'{label(f)} ({value(f, row[f])} vs {value(f, other[f])})' for f in feats.raw_feature],
                           feats.contrast, m, detailed)


def contrast_block(names, contrast, m, detailed):
    """Colour-coded contrast cards plus progressive-disclosure chart (biggest difference first)."""
    cards = []
    for k in contrast.abs().sort_values(ascending=False).index:
        badge, tone = contrast_badge(contrast[k])
        cards.append({
            'title': names[k],
            'badge': badge,
            'tone': tone,
            'body': compare_sentence(names[k], contrast[k]),
        })
    if detailed:
        ui.plot(charts.contrast(names, contrast, m))
        ui.factor_cards(cards)
    else:
        ui.factor_cards(cards)
        with st.expander(R['show_chart'], expanded=False):
            ui.plot(charts.contrast(names, contrast, m))
