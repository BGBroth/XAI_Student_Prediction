"""Small Streamlit helpers shared by the pages."""
import streamlit as st

from charts import RISK_COLOR, RISKS, ZONE_TINT
from wording import risk_history, risk_label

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


def risk_colors():
    """Colour cards and buttons by risk. Streamlit gives every element with key=... the CSS class
    st-key-<key>: containers with a key starting with 'card_high' and buttons with key 'open_high'
    get the high-risk colours, and so on."""
    css = ''
    for r in RISKS:
        text = '#1e293b' if r == 'medium' else 'white'
        css += f'''
        [class*="st-key-card_{r}"] {{ background: {ZONE_TINT[r]}; border-radius: 12px; padding: 12px 20px 20px; }}
        .st-key-open_{r} button {{ background: {RISK_COLOR[r]}; color: {text}; border: none; }}
        .st-key-open_{r} button:hover {{ filter: brightness(0.92); color: {text}; }}'''
    st.html(f'<style>{css}</style>')


def risk_card(risk, title, key):
    """Tinted box: title, risk level and what it meant in the past. risk = core.Advisor.risk(...)"""
    with st.container(key=f'card_{risk["level"]}_{key}'):
        st.caption(title)
        st.markdown(f'#### {risk_label(risk["level"])}')
        st.caption(risk_history(risk))
