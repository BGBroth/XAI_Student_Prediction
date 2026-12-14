"""Turns numbers into the advisor's language, using the texts in texts.toml."""
import math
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
