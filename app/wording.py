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

def ciu_sentence(name, ci, cu):
    """'**Money** strongly holds this student back.' from importance (CI) and utility (CU)."""
    importance = level(ci, _TH['importance'], ['small', 'moderate', 'large'])
    utility = level(cu, _TH['utility'], ['unfavourable', 'average', 'favourable'])
    return TEXT['ciu']['sentence'][utility].format(name=name, how=TEXT['ciu']['how'][importance])


def area_sentence(r):
    """r = one row of core.Advisor.coalition_ciu(...)"""
    return ciu_sentence(area_label(r.area), r.CI, r.CU)


def feature_sentence(r, student_row):
    """r = one row of core.Advisor.feature_ciu(...)"""
    f = r.raw_feature
    return ciu_sentence(f'{label(f)}: {value(f, student_row[f])}', r.CI, r.CU)


def best_case(cu, best_risk_level, current_risk_level):
    """What the student's risk would be if this area / feature were at its best value."""
    t = TEXT['ciu']['best_case']
    if cu >= 0.99:
        return t['already']
    return t['same' if best_risk_level == current_risk_level else 'text'].format(level=risk_label(best_risk_level))


def compare_sentence(name, contrast, a, b):
    """Contrastive CIU of student a vs b in one area or feature (name already readable), e.g.
    'In Money, #29 is clearly worse off than #22.'"""
    size = level(contrast, _TH['contrast'], ['same', 'moderate', 'large'])
    if size == 'same':
        return TEXT['compare']['sentence']['same'].format(name=name)
    direction = 'better' if contrast > 0 else 'worse'
    return TEXT['compare']['sentence'][direction].format(name=name, a=a, b=b, how=TEXT['compare']['how'][size])
