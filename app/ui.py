"""Small Streamlit helpers shared by the pages."""
import html
import re
import streamlit as st

from charts import RISK_COLOR, RISKS, ZONE_TINT
from wording import risk_history, risk_label

# Card colours by significance tone: (background, border, badge_bg, badge_text)
CARD_PALETTE = {
    'major_bad':  ('#fde2e2', '#e11d48', '#fecaca', '#991b1b'),
    'clear_bad':  ('#ffedd5', '#ea580c', '#fed7aa', '#9a3412'),
    'minor_bad':  ('#fef9c3', '#ca8a04', '#fef08a', '#854d0e'),
    'major_good': ('#dcfce7', '#16a34a', '#bbf7d0', '#166534'),
    'clear_good': ('#e6f9ed', '#22c55e', '#bbf7d0', '#15803d'),
    'minor_good': ('#f0fdf4', '#86efac', '#dcfce7', '#166534'),
    'neutral':    ('#f8fafc', '#cbd5e1', '#e2e8f0', '#475569'),
}


def go(**params):
    """Open another page. The page is kept in the URL (?risk=high&student=380), so reload keeps it."""
    st.query_params.clear()
    st.query_params.update({k: str(v) for k, v in params.items() if v is not None})


def link_button(label, **params):
    st.button(label, on_click=go, kwargs=params, type='tertiary')


def plot(fig):
    st.plotly_chart(fig, config={'displayModeBar': False})


def risk_colors():
    """Colour cards and buttons by risk. Streamlit gives every element with key=... the CSS class
    st-key-<key>: containers with a key starting with 'card_high' and buttons with key 'open_high'
    get the high-risk colours, and so on."""
    css = '''
    .st-key-advisor_brief { background: #f8fafc; border: 1px solid #cbd5e1; border-left: 5px solid #2563eb; border-radius: 10px; padding: 14px 20px; }
    .st-key-rec_box { background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 10px; padding: 12px 18px; }'''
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


def _fmt(text):
    """Escape HTML and convert **bold** markdown to <strong>."""
    return re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', html.escape(str(text)))


def factor_cards(cards):
    """Profile-style rounded cards coloured by significance, with a short explanation inside.
    Each card is a dict: title, badge, tone, body, optional value, optional extra."""
    items = []
    for c in cards:
        bg, border, pill_bg, pill_fg = CARD_PALETTE.get(c['tone'], CARD_PALETTE['neutral'])
        val_html = (f'<div style="font-size:13px;color:#334155;margin:4px 0 6px;">'
                    f'Current: <strong>{_fmt(c["value"])}</strong></div>'
                    if c.get('value') is not None else '')
        extra_html = (f'<div style="font-size:12.5px;color:#475569;margin-top:8px;padding-top:8px;'
                      f'border-top:1px solid rgba(15,23,42,0.08);">{_fmt(c["extra"])}</div>'
                      if c.get('extra') else '')
        items.append(
            f'<div style="background:{bg};border:1.5px solid {border};border-radius:12px;'
            f'padding:14px 16px;display:flex;flex-direction:column;justify-content:space-between;'
            f'min-height:132px;box-sizing:border-box;">'
            f'<div>'
            f'<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;margin-bottom:6px;">'
            f'<span style="font-weight:700;font-size:14.5px;color:#0f172a;line-height:1.25;">{_fmt(c["title"])}</span>'
            f'<span style="background:{pill_bg};color:{pill_fg};font-size:11.5px;font-weight:600;'
            f'padding:2px 8px;border-radius:999px;white-space:nowrap;">{_fmt(c["badge"])}</span>'
            f'</div>'
            f'{val_html}'
            f'<div style="font-size:13.5px;color:#1e293b;line-height:1.4;">{_fmt(c["body"])}</div>'
            f'</div>'
            f'{extra_html}'
            f'</div>'
        )
    grid_html = (
        '<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(215px,1fr));'
        'gap:12px;margin:6px 0 14px;">' + ''.join(items) + '</div>'
    )
    st.html(grid_html)
