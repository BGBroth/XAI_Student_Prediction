"""Landing page: all new students in three risk groups. One coloured column per group:
bar with the number of students, what the group meant in the past, and a button to open it."""
import streamlit as st

import charts
import ui
from wording import TEXT, risk_history, risk_label

T = TEXT['cohort']


def show(adv):
    counts = adv.cohort.risk.value_counts().to_dict()
    st.title(T['title'])
    st.write(T['intro'].format(n=len(adv.cohort)))
    ui.risk_colors()

    for col, level in zip(st.columns(3, gap='medium'), charts.RISKS):
        with col.container(key=f'card_{level}'):
            ui.plot(charts.risk_bar(level, counts[level], max(counts.values())))
            st.markdown(f'#### {risk_label(level)}')
            st.caption(risk_history({'level': level, **adv.bands_1b[level]}))
            st.button(T['open'], key=f'open_{level}', on_click=ui.go, kwargs={'risk': level}, width='stretch')
