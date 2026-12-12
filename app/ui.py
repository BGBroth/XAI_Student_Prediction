"""Small Streamlit helpers shared by the pages."""
import streamlit as st

from wording import risk_label

BADGE_COLOR = {'high': 'red', 'medium': 'orange', 'low': 'green'}


def go(**params):
    """Open another page. The page is kept in the URL (?risk=high&student=380), so reload keeps it."""
    st.query_params.clear()
    st.query_params.update({k: str(v) for k, v in params.items() if v is not None})


def link_button(label, **params):
    st.button(label, on_click=go, kwargs=params, type='tertiary')


def risk_badge(level):
    st.badge(risk_label(level), color=BADGE_COLOR[level])


def plot(fig):
    st.plotly_chart(fig, config={'displayModeBar': False})
