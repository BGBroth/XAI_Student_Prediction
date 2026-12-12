"""Landing page: all new students in three risk groups."""
import streamlit as st

import charts
import ui
from wording import TEXT, risk_history

T = TEXT['cohort']


def show(adv):
    counts = adv.cohort.risk.value_counts().to_dict()
    st.title(T['title'])
    st.write(T['intro'].format(n=len(adv.cohort)))
    ui.plot(charts.risk_overview(counts))

    for col, level in zip(st.columns(3), charts.RISKS):
        with col.container(border=True):
            ui.risk_badge(level)
            st.markdown(f'## {counts[level]}')
            st.caption(risk_history({'level': level, **adv.bands_1b[level]}))
            st.button(T['open'], key=level, on_click=ui.go, kwargs={'risk': level},
                      type='primary' if level == 'high' else 'secondary', width='stretch')
