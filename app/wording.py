"""Turns numbers into the advisor's language, using the texts in texts.toml."""
import tomllib
from pathlib import Path

from src.advisor import decode

TEXT = tomllib.loads((Path(__file__).parent / 'texts.toml').read_text(encoding='utf-8'))
_TH = TEXT['ciu']['thresholds']


def level(x, thresholds, names):
    """Which of the names x falls into, e.g. level(0.2, [0.15, 0.35], [small, moderate, large]) = moderate."""
    return names[sum(abs(x) >= t for t in thresholds)]


# ---- names -------------------------------------------------------------------

def label(feature):
    return TEXT['features'].get(feature, feature)


def value(feature, v):
    return decode(feature, v, max_len=60)


def area_label(area):
    return TEXT['areas'][area]['label']


def area_description(area):
    return TEXT['areas'][area]['description']


def risk_label(risk_level):
    return TEXT['risk'][risk_level]['label']


def risk_history(risk):
    """risk = core.Advisor.risk(...)"""
    return TEXT['risk'][risk['level']]['history'].format(dropout=risk['dropout_rate'])


# ---- CIU in words --------------------------------------------------------------

def is_negligible(ci):
    return abs(float(ci)) < _TH['negligible']


def ciu_sentence(name, ci, cu):
    """'**Money** strongly holds this student back.' from importance (CI) and utility (CU)."""
    if is_negligible(ci):
        return TEXT['ciu']['sentence']['negligible'].format(name=name)
    importance = level(ci, _TH['importance'], ['small', 'moderate', 'large'])
    utility = level(cu, _TH['utility'], ['unfavourable', 'average', 'favourable'])
    return TEXT['ciu']['sentence'][utility].format(name=name, how=TEXT['ciu']['how'][importance])


def impact_badge(ci, cu):
    """Plain-language significance (label, tone) for colour-coded advisor cards."""
    if is_negligible(ci):
        return 'Almost no effect', 'neutral'
    importance = level(ci, _TH['importance'], ['small', 'moderate', 'large'])
    utility = level(cu, _TH['utility'], ['unfavourable', 'average', 'favourable'])
    if utility == 'unfavourable':
        return {
            'large': ('Major barrier', 'major_bad'),
            'moderate': ('Clear barrier', 'clear_bad'),
            'small': ('Minor barrier', 'minor_bad'),
        }[importance]
    if utility == 'favourable':
        return {
            'large': ('Major strength', 'major_good'),
            'moderate': ('Clear strength', 'clear_good'),
            'small': ('Minor strength', 'minor_good'),
        }[importance]
    return 'About average', 'neutral'


def card_explanation(ci, cu):
    """Short explanation for inside a coloured factor card (without repeating the card title)."""
    if is_negligible(ci):
        return 'Has almost no effect for this student.'
    importance = level(ci, _TH['importance'], ['small', 'moderate', 'large'])
    utility = level(cu, _TH['utility'], ['unfavourable', 'average', 'favourable'])
    how = TEXT['ciu']['how'][importance].capitalize()
    if utility == 'unfavourable':
        return f'{how} holds this student back.'
    if utility == 'favourable':
        return f'{how} helps this student.'
    return 'About average for this student.'


def contrast_badge(contrast):
    """Significance (label, tone) for a Compare card."""
    size = level(contrast, _TH['contrast'], ['same', 'moderate', 'large'])
    if size == 'same':
        return 'About the same', 'neutral'
    if contrast > 0:
        return ('Clearly better', 'major_good') if size == 'large' else ('A bit better', 'minor_good')
    return ('Clearly worse', 'major_bad') if size == 'large' else ('A bit worse', 'clear_bad')


def area_sentence(r):
    """r = one row of core.Advisor.coalition_ciu(...)"""
    return ciu_sentence(area_label(r.area), r.CI, r.CU)


def feature_sentence(r, student_row):
    """r = one row of core.Advisor.feature_ciu(...)"""
    f = r.raw_feature
    return ciu_sentence(f'{label(f)}: {value(f, student_row[f])}', r.CI, r.CU)


def best_case(cu, best_risk_level, current_risk_level, ci=1.0):
    """What the student's risk would be if this area / feature were at its best value."""
    if is_negligible(ci):
        return ''
    t = TEXT['ciu']['best_case']
    if cu >= 0.99:
        return t['already']
    return t['same' if best_risk_level == current_risk_level else 'text'].format(level=risk_label(best_risk_level))


def compare_sentence(name, contrast):
    """Contrastive CIU of this student vs the other student in one area or feature (name already
    readable), e.g. 'In Money, this student is clearly worse off than the other student.'"""
    size = level(contrast, _TH['contrast'], ['same', 'moderate', 'large'])
    if size == 'same':
        return TEXT['compare']['sentence']['same'].format(name=name)
    direction = 'better' if contrast > 0 else 'worse'
    return TEXT['compare']['sentence'][direction].format(name=name, how=TEXT['compare']['how'][size])


# ---- How sure is the model? ------------------------------------------------------

_R = TEXT['student']['reliability']


def out_of_100(rate):
    """Dropout rate as whole students out of 100."""
    return int(round(rate * 100))


def band_sentence(risk_level, dropout_rate):
    """'Of 100 students rated High risk, 83 dropped out and 17 stayed.'"""
    dropped = out_of_100(dropout_rate)
    return _R['band'].format(risk=risk_label(risk_level), dropped=dropped, stayed=100 - dropped)


def group_sentences(rel, risk_level, band_rate):
    """How reliable the model is for students like this one (core.Advisor.group_reliability).
    Returns (sentence, verdict, tone), tone = 'warning' (less sure), 'info' (more sure or just
    different, for medium risk) or 'calm' (about as reliable as for the whole band)."""
    if rel is None:
        return None, _R['too_small'], 'calm'
    risk = risk_label(risk_level).lower()
    group, band = out_of_100(rel['dropout_rate']), out_of_100(band_rate)
    sentence = _R['group'].format(risk=risk, area=area_label(rel['driver']), dropped=group)
    gap = group - band
    if abs(gap) < _R['gap']:
        return sentence, _R['same'].format(risk=risk), 'calm'
    words = dict(risk=risk, dropped=group, band=band, more_fewer=_R['more' if gap > 0 else 'fewer'])
    if risk_level == 'medium':                    # medium risk predicts neither outcome: just say how it differs
        return sentence, _R['different'].format(**words), 'info'
    # high risk warns of dropping out: fewer dropouts = less sure. Low risk: more dropouts = less sure.
    less_sure = (gap < 0) == (risk_level == 'high')
    return sentence, _R['less_sure' if less_sure else 'more_sure'].format(**words), 'warning' if less_sure else 'info'


def mistake_summary(comp, risk_level):
    """One line on how alike the model saw this student and the other student (core.Advisor.compare)."""
    big = comp.loc[comp.contrast.abs() >= _TH['contrast'][0]]
    if big.empty:
        return _R['summary_same_medium' if risk_level == 'medium' else 'summary_same']
    top = big.reindex(big.contrast.abs().sort_values(ascending=False).index).area.head(2)
    return _R['summary_diff'].format(areas=join_list([f'**{area_label(a)}**' for a in top]))


# ---- Plain-language advisor summaries ------------------------------------------

def join_list(items):
    """['a', 'b', 'c'] -> 'a, b and c'."""
    items = [x for x in items if x]
    if not items:
        return ''
    if len(items) == 1:
        return items[0]
    return ', '.join(items[:-1]) + ' and ' + items[-1]


def action_phrase(actions):
    """Turn a list of raw feature names into a readable action phrase."""
    phrases = [TEXT['actions'].get(f, label(f)) for f in actions]
    return join_list(phrases)


def recourse_sentence(rec):
    """One plain-English recommendation from core.Advisor.best_interventions(...)."""
    cur = rec['current_level']
    if cur == 'low':
        return 'This student is already at **Low risk** — no urgent enrollment changes are needed.'
    if not rec['available']:
        return ('All four support levers (tuition, debt, scholarship, first-choice course) are already '
                'at their best for this student. Focus on 1st-semester academic support instead.')
    if rec['improves_band']:
        best = rec['improves_band']
        msg = (f'Fastest way to reach **{risk_label(best["level"])}**: '
               f'**{action_phrase(best["actions"])}**.')
        if best['level'] != 'low' and rec['reaches_low']:
            low = rec['reaches_low']
            msg += f' To reach **Low risk**, combine **{action_phrase(low["actions"])}**.'
        return msg
    if rec['best_overall']:
        best = rec['best_overall']
        return (f'None of these four support options alone move the student out of **{risk_label(cur)}**. '
                f'However, **{action_phrase(best["actions"])}** improves the outlook most — combine this with '
                f'1st-semester study support (see **Next semester**).')
    return (f'Changing these enrollment options barely shifts the outlook — this student remains at '
            f'**{risk_label(cur)}**. Focus on 1st-semester study support (see **Next semester**).')


def progress_sentence(before_risk, after_risk):
    """Describe how the risk changed between Now and With these changes, even inside the same band."""
    b_lvl, a_lvl = before_risk['level'], after_risk['level']
    delta = after_risk['score'] - before_risk['score']
    if abs(delta) < 0.015 and b_lvl == a_lvl:
        return 'These changes have **almost no effect** on the staying outlook.'
    if b_lvl != a_lvl:
        verb = 'improves' if delta > 0 else 'worsens'
        return f'Outlook **{verb}** from **{risk_label(b_lvl)}** to **{risk_label(a_lvl)}**.'
    # Same band, but meaningful shift inside it
    strength = 'clearly' if abs(delta) >= 0.08 else 'slightly'
    if delta > 0:
        next_band = {'high': 'Medium risk', 'medium': 'Low risk', 'low': 'an even safer position'}[b_lvl]
        return f'Outlook moves **{strength} closer to {next_band}**, though it still stays within **{risk_label(a_lvl)}**.'
    return f'Outlook becomes **{strength} worse**, staying within **{risk_label(a_lvl)}**.'


def traverse_sentence(tr, feature_label, adv):
    """One-sentence takeaway for a single-feature traversal chart."""
    cur = tr[tr.is_student].iloc[0]
    best = tr.loc[tr.score.idxmax()]
    cur_lvl = adv.risk(float(cur.score))['level']
    best_lvl = adv.risk(float(best.score))['level']
    delta = float(best.score - cur.score)

    cur_val = str(cur.label)
    best_val = str(best.label)
    if delta < 0.02 or cur_val == best_val:
        return f'Currently **{cur_val}** ({risk_label(cur_lvl)}). Other values of **{feature_label}** do not meaningfully improve the outlook.'
    if best_lvl != cur_lvl:
        return (f'Currently **{cur_val}** ({risk_label(cur_lvl)}). '
                f'At **{best_val}**, the student would move to **{risk_label(best_lvl)}**.')
    how = 'noticeably' if delta >= 0.08 else 'slightly'
    return (f'Currently **{cur_val}** ({risk_label(cur_lvl)}). '
            f'At **{best_val}**, the outlook improves {how}, though the student remains at **{risk_label(cur_lvl)}**.')


def _format_target_pairs(pairs, enrolled):
    parts = [f'**{a} of {enrolled} subjects** (avg. grade ≥ **{g:.1f}**)' for a, g in pairs]
    if len(parts) == 1:
        return parts[0]
    return ', '.join(parts[:-1]) + ' or ' + parts[-1]


def sem1_summary(targets, peers, current_level):
    """Plain-English summary lines for the Next semester tab."""
    if not targets.get('available'):
        return [TEXT['student']['next']['unavailable']]

    enrolled = targets['enrolled']
    lines = []
    low_pairs, med_pairs = targets['low'], targets['medium']

    if low_pairs:
        goal = 'To stay at Low risk' if current_level == 'low' else 'To reach Low risk'
        lines.append(f'🎯 **{goal}:** pass at least {_format_target_pairs(low_pairs, enrolled)}.')
    else:
        lines.append('⚠️ **Low risk** cannot be reached through 1st-semester grades alone.')

    if current_level in ('high', 'medium') and not low_pairs or current_level == 'high':
        if med_pairs:
            goal = 'To stay at Medium risk' if current_level == 'medium' else 'To reach Medium risk'
            lines.append(f'🟡 **{goal}:** pass at least {_format_target_pairs(med_pairs, enrolled)}.')
        elif current_level == 'high':
            lines.append('⚠️ Even passing all subjects with high grades keeps this student in **High risk** after semester 1 — close ongoing follow-up is advised.')

    if peers and peers['n'] and peers['grade'] == peers['grade']:  # not NaN
        passed = int(round(min(peers['approved'], enrolled)))
        scope = 'in the same course' if peers.get('same_course', True) else 'across courses (too few in the same course)'
        caution = ' *(small sample — interpret with caution)*' if peers.get('pool_size', peers['n']) < 5 else ''
        lines.append(
            f'👥 **Real precedent:** among **{peers["n"]} similar past students** {scope} who stayed, '
            f'the typical student passed **{passed} of {enrolled} subjects** with an average grade of **{peers["grade"]:.1f}**.{caution}'
        )
    return lines


def advisor_brief(coal, rec, targets, current_level):
    """Three concise plain-English bullets for the top Advisor Brief card."""
    # 1. Main reasons
    if current_level == 'low':
        helpers = coal[(~coal.CI.map(is_negligible)) & (coal.Cinfl > 0)].sort_values('Cinfl', ascending=False)
        top = [area_label(a) for a in helpers.area.head(2)]
        why = (f'Supported mainly by **{join_list(top)}**.'
               if top else 'No major risk factors stand out for this student.')
    else:
        barriers = coal[(~coal.CI.map(is_negligible)) & (coal.Cinfl < 0)].sort_values('Cinfl')
        top = [area_label(a) for a in barriers.area.head(2)]
        act_barriers = barriers[barriers.actionable]
        if top:
            why = f'Driven mainly by **{join_list(top)}**.'
            if len(act_barriers):
                why += f' You can directly work on **{join_list([area_label(a) for a in act_barriers.area])}**.'
            else:
                why += ' The main drivers are background factors that cannot be changed directly.'
        else:
            why = 'Risk comes from a mix of smaller factors rather than one single issue.'

    # 2. Before semester 1
    help_line = recourse_sentence(rec)

    # 3. 1st-semester goal
    if not targets.get('available'):
        next_line = 'No 1st-semester grade data is available for this course.'
    else:
        enrolled = targets['enrolled']
        if targets['low']:
            verb = 'stay at' if current_level == 'low' else 'reach'
            next_line = f'Pass at least {_format_target_pairs(targets["low"], enrolled)} to {verb} **Low risk**.'
        elif targets['medium']:
            verb = 'stay at' if current_level == 'medium' else 'reach'
            next_line = (f'Pass at least {_format_target_pairs(targets["medium"], enrolled)} to {verb} **Medium risk** '
                         f'(Low risk is not reachable in semester 1 alone).')
        else:
            next_line = 'Close mentoring is needed — 1st-semester grades alone do not move this student out of High risk.'

    return {'why': why, 'help': help_line, 'next': next_line}


def meeting_notes(student_id, row, risk, brief):
    """Plain-text summary (no markdown stars) ready to copy into advising notes."""
    clean = lambda s: s.replace('**', '')
    return '\n'.join([
        f'Student #{student_id} — {risk_label(risk["level"])} ({risk_history(risk)})',
        f'Course: {value("Course", row["Course"])} | Age: {int(row["Age at enrollment"])} | '
        f'Admission grade: {row["Admission grade"]:.0f}/200',
        f'Tuition paid: {value("Tuition fees up to date", row["Tuition fees up to date"])} | '
        f'Owes university: {value("Debtor", row["Debtor"])} | '
        f'Scholarship: {value("Scholarship holder", row["Scholarship holder"])}',
        '',
        f'- Why this risk: {clean(brief["why"])}',
        f'- Before semester 1: {clean(brief["help"])}',
        f'- 1st-semester goal: {clean(brief["next"])}',
        '',
        '(Note: Based on historical patterns in past student data, not guaranteed causes.)',
    ])
