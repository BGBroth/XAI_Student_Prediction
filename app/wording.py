"""Turns numbers into the advisor's language, using the texts in texts.toml."""
import math
import tomllib
from pathlib import Path

from src.advisor import decode, risk_level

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

def position(ci, cu):
    """py-ciu returns a placeholder CU of zero when the score never varies."""
    return 'flat' if ci == 0 else level(cu, _TH['utility'], ['lower', 'middle', 'upper'])


def ciu_sentence(name, ci, cu):
    """Describe the tested range width and the score's position within it."""
    importance = level(ci, _TH['importance'], ['small', 'moderate', 'large'])
    return TEXT['ciu']['sentence'][position(ci, cu)].format(name=name, width=TEXT['ciu']['width'][importance])


def area_sentence(r):
    """r = one row of core.Advisor.coalition_ciu(...)"""
    return ciu_sentence(area_label(r.area), r.CI, r.CU)


def signed_points(x):
    """Keep the sign of contributions smaller than the displayed precision."""
    points = 100 * x
    return f'{points:+.2g}' if 0 < abs(points) < 0.005 else f'{points:+.2f}'


def _fact(row, f):
    """Use the recorded value, including the negative state of binary fields."""
    phrase = TEXT['student']['facts'].get(f)
    if isinstance(phrase, list):
        return phrase[int(row[f])]
    v = value(f, row[f])
    return phrase.format(v=v) if phrase else f'{label(f)} ({v})'


def _join(items):
    return ' and '.join(items) if len(items) < 3 else ', '.join(items[:-1]) + ' and ' + items[-1]


def highlights(row, terms, background=()):
    """Summarise both directions in the six leading fields of the SHAP chart."""
    t = TEXT['student']['why']
    top = terms.sort_values(key=abs, ascending=False).head(6)

    def describe(group):
        facts = [t['background'] if f in background else _fact(row, f) for f in group.index]
        return _join(list(dict.fromkeys(facts))[:3])

    higher, lower = describe(top[top < 0]), describe(top[top > 0])
    if higher and lower:
        return t['both'].format(higher=higher, lower=lower)
    if higher or lower:
        return t['higher' if higher else 'lower'].format(facts=higher or lower)
    return ''


def check_question(row):
    fees, debt = row['Tuition fees up to date'], row['Debtor']
    if not fees:
        return TEXT['student']['why']['fees']
    key = 'debt_fees' if debt else 'open'
    return TEXT['student']['why'][key]


def area_story(r, terms):
    """Describe the signed total and tested alternatives without implying an intervention."""
    t = TEXT['student']['area']
    if terms.isna().any() or not all(map(math.isfinite, (r.CI, r.ymin, r.ymax))):
        return t['missing']
    if r.CI == 0:
        return t['flat_plain']
    lo, hi = map(risk_label, (risk_level(r.ymin), risk_level(r.ymax)))
    parts = []
    # One point is a display unit on the 0–100 scale, not an importance cutoff.
    if r.CI < 0.01:
        parts.append(t['little' if abs(terms.sum()) < 0.01 else 'narrow'])
    elif abs(terms.sum()) < 0.01 and terms.max() >= 0.01 and terms.min() <= -0.01:
        parts.append(t['balance'])
    if lo != hi:
        parts.append(t['bands'].format(first=lo, last=hi))
    else:
        parts.append(t['one_band'].format(band=lo))
    if r.CI < 0.01:
        return ' '.join(parts)
    if r.CU == 1 or r.CU == 0:
        parts.append(t['highest_plain' if r.CU == 1 else 'lowest_plain'])
    elif position(r.CI, r.CU) in ('upper', 'lower'):
        parts.append(t[position(r.CI, r.CU)])
    return ' '.join(parts)


def compare_records(a, b):
    """Describe recorded similarities and differences without attributing the score gap."""
    t = TEXT['student']['compare']
    if a.Course == b.Course:
        course = t['course'].format(course=value('Course', a.Course))
    else:
        course = t['courses'].format(a=a.name, b=b.name, first=value('Course', a.Course), second=value('Course', b.Course))
    grades = t['grades'].format(a=a.name, b=b.name, first=a['Admission grade'], second=b['Admission grade'])
    details = []
    for row, other in [(a, b), (b, a)]:
        facts = [fact for f, fact in t['money'].items() if row[f] and not other[f]]
        if facts:
            details.append(t['only'].format(id=row.name, facts=_join(facts)))
    if not details:
        details.append(t['match'])
    elif a['Tuition fees up to date'] and b['Tuition fees up to date']:
        details.insert(0, t['both'])
    return ' '.join([course, grades, *details])


def remaining_upward(ci, cu):
    """Gap to the highest evaluated class 0 score, independent of feasibility."""
    if ci is None:
        return None
    if ci == 0:
        return 0.0  # CU is undefined for a flat range.
    if cu is None or not (0 < ci <= 1 and 0 <= cu <= 1):
        return None
    return ci * (1 - cu)


def discussion(row, terms, areas):
    """Ground one conversation in the recorded profile, never the simulated values."""
    t = TEXT['student']['discussion']
    money = areas.loc['Money']
    gap = remaining_upward(money.CI, money.CU)
    fees, debt, award = 'Tuition fees up to date', 'Debtor', 'Scholarship holder'
    checks = []
    if row[debt]:
        checks.append(debt)
    if not row[fees]:
        checks.append(fees)
    if checks:
        topic = 'both' if len(checks) == 2 else ('debt' if row[debt] else 'fees')
        facts = [t[topic]]
        if money.CI == 0:
            facts.append(t['flat'])
        elif gap is not None and money.CU == 0:
            facts.append(t['lowest'])
        elif topic == 'debt' and terms[debt] < 0 < terms[fees]:
            counter = 'with_award' if row[award] and terms[award] > 0 else 'current'
            facts.append(t[counter])
        elif topic == 'fees' and terms[fees] < 0 < terms[debt]:
            facts.append(t['no_debt'])
        return ' '.join(facts), t['ask_' + topic], checks

    # Historical results can prompt a question about preparation, never a grade change.
    prior = areas.loc['Prior education']
    grades = ['Previous qualification (grade)', 'Admission grade']
    if (remaining_upward(prior.CI, prior.CU) is not None
            and position(prior.CI, prior.CU) == 'lower' and (terms[grades] < 0).all()):
        facts = t['preparation'].format(previous=row[grades[0]], admission=row[grades[1]])
        return facts, t['ask_preparation'], checks

    facts = t['clear_award' if row[award] else 'clear']
    if gap == 0 and money.CI > 0:
        facts += ' ' + t['highest']
    return facts, t['open'], checks


def scenario_result(before, after):
    t = TEXT['student']['help']
    if before['score'] == after['score']:
        return t['same_score']
    bands = t['same_band' if before['level'] == after['level'] else 'new_band']
    summary = bands.format(before=risk_label(before['level']), after=risk_label(after['level']))
    if abs(after['score'] - before['score']) < 0.01:
        return t['small'].format(bands=summary)
    direction = t['more' if after['score'] > before['score'] else 'less']
    return t['direction'].format(direction=direction, bands=summary)


def response_explanation(terms, singles, edited, alternative, delta, money):
    """Explain a reversal, counterweight or joint response only when supported."""
    t = TEXT['student']['response']
    parts = []
    changed = terms.loc[edited, 'shift'].sum()
    # An attribution can move against the prediction. The unedited inputs did not change.
    if changed * delta < 0 and abs(changed) >= 0.01:
        entry = _fact(alternative, edited[0]) if len(edited) == 1 else t['edits']
        parts.append(t['offset' if changed > 0 else 'reverse'].format(entry=entry))
    elif all(f in money.members for f in edited):
        financial = terms.loc[money.members]
        old, new = financial.recorded.sum(), financial.scenario.sum()
        gap = remaining_upward(money.CI, money.CU)
        if ((financial.scenario > 0).all() and not (financial.recorded > 0).all()
                and gap is not None and math.isclose(delta, gap, abs_tol=1e-7)):
            parts.append(t['all'])
        elif old * new < 0:
            parts.append(t['turn_up' if new > 0 else 'turn_down'])
        elif len(edited) == 1 and financial.scenario[edited[0]] * new < 0:
            fixed = financial.scenario.drop(edited)
            facts = _join([_fact(alternative, f) for f in fixed.index if fixed[f] * new > 0])
            parts.append(t['still_low' if new > 0 else 'still_high'].format(facts=facts))

    # Reuse the one-point display convention for the direct joint vs separate tests.
    if singles and abs(delta - sum(singles.values())) >= 0.01:
        parts.append(t['higher' if delta > sum(singles.values()) else 'lower'])
    elif len(singles) == 2 and min(singles.values()) <= -0.01 and max(singles.values()) >= 0.01:
        up, down = sorted(singles, key=singles.get, reverse=True)
        parts.append(t['opposed'].format(up=label(up), down=label(down)))
    return ' '.join(parts)


def grid_summary(bands):
    t = TEXT['student']['next']
    names = [risk_label(b) for b in bands]
    if len(bands) == 1:
        return t['only'].format(band=names[0]) + (' ' + t['low'] if bands == ['low'] else '')
    return t['bands'].format(bands=_join(names)) + (' ' + t['no_low'] if 'low' not in bands else '')


def area_explanation(r, terms):
    """Sum the existing field attributions, without estimating new Shapley values."""
    t = TEXT['student']['area']
    if (not all(map(math.isfinite, terms)) or not math.isfinite(r.CI)
            or (r.CI > 0 and not all(map(math.isfinite, (r.ymin, r.ymax, r.CU))))):
        return t['missing']

    net = terms.sum()
    positive, negative = terms[terms > 0].sum(), terms[terms < 0].sum()
    mixed = positive > 0 and negative < 0
    attribution = t['offset' if mixed else 'net'].format(
        net=signed_points(net), positive=signed_points(positive), negative=signed_points(negative))
    if r.CI == 0:
        return f"{attribution} {t['flat']}"

    span = t['mixed' if mixed else 'span'].format(low=100 * r.ymin, high=100 * r.ymax, span=100 * r.CI)
    where = 'lowest' if r.CU == 0 else 'highest' if r.CU == 1 else 'inside'
    context = f"{span} {t[where].format(cu=r.CU)}"
    if (net < 0 and r.CU > 0.5) or (net > 0 and r.CU < 0.5):
        contrast = t['above' if r.CU > 0.5 else 'below']
        context += ' ' + contrast.format(mid=100 * (r.ymin + r.ymax) / 2)
    return f'{attribution}\n\n{context}'


def feature_sentence(r, student_row):
    """r = one row of core.Advisor.feature_ciu(...)"""
    f = r.raw_feature
    return ciu_sentence(f'{label(f)}: {value(f, student_row[f])}', r.CI, r.CU)


def best_case(ci, cu, best_risk_level, current_risk_level):
    """Risk band at the highest sampled non-dropout score."""
    t = TEXT['ciu']['best_case']
    if ci == 0:
        return ''
    if cu >= 1:
        return t['already']
    return t['same' if best_risk_level == current_risk_level else 'text'].format(level=risk_label(best_risk_level))


def compare_sentence(name, contrast, a, b):
    """Compare within-range positions, weighted by the focal student's CI."""
    if math.isnan(contrast) or contrast == 0:
        key = 'flat' if math.isnan(contrast) else 'same'
        return TEXT['compare']['sentence'][key].format(name=name)
    size = level(contrast, _TH['contrast'], ['small', 'moderate', 'large'])
    direction = 'higher' if contrast > 0 else 'lower'
    return TEXT['compare']['sentence'][direction].format(name=name, a=a, b=b, how=TEXT['compare']['how'][size])
