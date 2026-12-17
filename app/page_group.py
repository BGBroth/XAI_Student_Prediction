"""One risk group: students grouped by their main CIU problem (main strength for low risk)."""
import streamlit as st

import ui
from wording import TEXT, area_description, area_label, risk_label, value

T = TEXT['group']


def show(adv, level, area=None):
    ui.link_button(T['back'])
    group = adv.group(level)
    st.title(T['title'].format(risk=risk_label(level), n=len(group)))

    # Main problem (or strength) per student, from CIU. Low risk students rarely have a problem.
    key = 'main_strength' if level == 'low' else 'main_problem'
    areas = group[key].fillna(T['none'])
    counts = areas.value_counts()
    choice = st.segmented_control(
        T['by_strength'] if level == 'low' else T['by_problem'],
        [T['all']] + list(counts.index), default=area or T['all'],
        format_func=lambda a: T['all'] if a == T['all'] else f'{area_label(a) if a != T["none"] else a} ({counts[a]})')
    if choice and choice != (area or T['all']):
        ui.go(risk=level, area=None if choice == T['all'] else choice)
        st.rerun()
    if area and area != T['none']:
        st.caption(area_description(area))
    if area:
        group = group[areas == area]

    st.caption(T['pick'])
    raw = adv.raw_test_1b.loc[group.index]
    c = T['columns']
    table = {
        c['student']: group.index,
        c['course']: [value('Course', v) for v in raw['Course']],
        c['age']: raw['Age at enrollment'],
        c['admission']: raw['Admission grade'].round(0),
        c['tuition']: [value('Tuition fees up to date', v) for v in raw['Tuition fees up to date']],
        c['debtor']: [value('Debtor', v) for v in raw['Debtor']],
        c['scholarship']: [value('Scholarship holder', v) for v in raw['Scholarship holder']],
    }
    if not area:   # with one area picked, this column would be the same for everyone
        table[T['by_strength'] if level == 'low' else T['by_problem']] = [
            area_label(a) if a != T['none'] else a for a in areas[group.index]]
    picked = st.dataframe(table, hide_index=True, on_select='rerun', selection_mode='single-cell',
                          key=f'students_{level}_{area}',
                          column_config={c['student']: st.column_config.NumberColumn(format='#%d')})
    if picked.selection.cells:
        row_idx = picked.selection.cells[0][0]
        ui.go(risk=level, area=area, student=int(group.index[row_idx]))
        st.rerun()
