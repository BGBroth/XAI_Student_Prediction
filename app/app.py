"""Student Advisor app. Run from the repository root: streamlit run app/app.py

The page shown depends on the URL:  /  ->  ?risk=high  ->  ?risk=high&area=Money  ->  ...&student=380
"""
import streamlit as st

from core import Advisor  # import first: it makes src/ importable for the other modules
import page_cohort
import page_group
import page_student
import ui
from wording import TEXT

st.set_page_config(page_title=TEXT['app']['title'], layout='wide')


@st.cache_resource
def advisor():
    return Advisor()


adv = advisor()
ui.risk_colors()
q = st.query_params
if 'student' in q:
    page_student.show(adv, int(q['student']), q['risk'], q.get('area'))
elif 'risk' in q:
    page_group.show(adv, q['risk'], q.get('area'))
else:
    page_cohort.show(adv)
