"""One student: why this risk, what can help, next semester, compare. (Built in steps 8-11.)"""
import streamlit as st

import ui
from wording import TEXT, risk_history, risk_label

T = TEXT['student']


def show(adv, i, level, area=None):
    ui.link_button(T['back'].format(risk=risk_label(level)), risk=level, area=area)
    row = adv.student(i)
    risk = adv.risk(adv.score(row))
    st.title(T['title'].format(id=i))
    ui.risk_badge(risk['level'])
    st.caption(risk_history(risk))
