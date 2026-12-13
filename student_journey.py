"""Student journey demo. Existing project files stay unchanged."""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from functools import lru_cache
from html import escape
from pathlib import Path
from types import SimpleNamespace

import ipywidgets as W
import numpy as np
import pandas as pd
import shap

from src import advisor as A, ciu_coalitions as K, ciu_explain as C, train_stages as T


# Keep the settings selected by the shared 5-fold runs in the xai-student environment.
# Avoid repeating the 120 fits per stage during the demonstration.
PARAMS = {"1b": (200, 10), "2": (100, 10), "3": (200, None)}
STAGES = tuple(PARAMS)
NAMES = ("Enrollment", "Semester 1", "Semester 2")
TERMS = (T.SEM1_FEATURES, T.SEM2_FEATURES)
FEE, DEBT = T.TUITION_FEATURES
GRANT = "Scholarship holder"
MONEY = (FEE, DEBT, GRANT)
FIN_GROUP = next(k for k, v in K.VARIANTS["C: advisor (can we act on it?)"][1].items()
                 if set(v) == set(MONEY))


def _fit(stage, seed=42, verbose=False, return_encoder=True):
    """Same columns, split, encoder, estimator and refit settings as train_stages."""
    X, y = T.load_data()
    train, test, yt, yv = T.train_test_split(
        X[T.stage_features(stage, X)], y, test_size=0.2,
        random_state=T.RANDOM_STATE, stratify=y)
    train, test, encoder = T._onehot(train, test, T.DEFAULT_ONEHOT_FEATURES)
    trees, depth = PARAMS[stage]
    model = T.RandomForestClassifier(
        n_estimators=trees, max_depth=depth, min_samples_split=5,
        class_weight="balanced", random_state=T.RANDOM_STATE)
    model.fit(train, yt)
    run = (model, train, test, yt, yv)
    return (*run, encoder) if return_encoder else run


def _load_pipeline():
    # A private package-qualified name resolves the root file's relative imports.
    # Only this instance uses the fast refit. Other notebooks retain the usual trainer.
    path = Path(__file__).with_name("advisor_pipeline.py")
    spec = importlib.util.spec_from_file_location("src._journey_pipeline", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    mod.get_stage_model_and_testset = _fit
    return mod


P = _load_pipeline()


def _stages(p):
    model, train, test, _, y, enc = _fit("3")
    if not y.equals(p.y_test):
        raise ValueError("Student split mismatch")
    runs = [
        (p.model_1b, p.R_train_1b, p.R_test_1b, p.X_test_1b, p.encoder_1b),
        (p.model_s2, p.R_train_s2, p.R_test_s2, p.X_test_s2, p.encoder_s2),
        (model, C.raw_stage_rows(train, "3"), C.raw_stage_rows(test, "3"), test, enc),
    ]
    for i, (m, raw_train, raw, X, encoder) in enumerate(runs):
        if not raw.index.equals(p.y_test.index) or list(m.classes_) != [0, 1]:
            raise ValueError("Unexpected test order or model classes")
        if not raw[p.R_test_1b.columns].equals(p.R_test_1b):
            raise ValueError("Enrollment data changed across models")
        vocab = dict(P.ADVISOR_COALITIONS)
        vocab.update({NAMES[j+1]: fields for j, fields in enumerate(TERMS[:i])})
        members = sum(vocab.values(), [])
        if sorted(members) != sorted(raw.columns):
            raise ValueError("Each available field must belong to one coalition")
        yield SimpleNamespace(
            model=m, train=raw_train, raw=raw, X=X, encoder=encoder, vocab=vocab,
            explainer=shap.TreeExplainer(m) if i else p.shap_explainer_1b,
            scores=pd.Series(A.staying_score(m, X), index=raw.index),
        )


DEMO = (2405, 2001, 1127)  # original CSV indices, never test-set positions
TERM_LABELS = ("Credited units", "Enrolled units", "Evaluations", "Passed units",
               "Average grade /20", "Units without evaluations")
SHORT = dict(zip(P.ADVISOR_COALITIONS, (
    "Finances", "Programme and schedule", "Previous education and application",
    "Personal and family background", "Economy")))
LABELS = {c: f"S{i} {name.lower()}" for i, fields in enumerate(TERMS, 1)
          for c, name in zip(fields, TERM_LABELS)}
LABELS.update({FEE: "Tuition up to date", DEBT: "University debt", GRANT: "Scholarship",
               "Application order": "Application order"})


def label(c):
    return LABELS.get(c, SHORT.get(c, A.label(c)))


@dataclass(frozen=True)
class Goal:
    enrolled: int
    passed: int
    grade: float

    def __post_init__(self):
        if not (1 <= self.passed <= self.enrolled and 10 <= self.grade <= 20):
            raise ValueError("Choose a positive pass target and a grade from 10 to 20.")


@dataclass
class Assessment:
    raw: pd.Series
    stay: float
    base: float
    impacts: pd.Series
    areas: pd.DataFrame

    @property
    def drop(self):
        return 1 - self.stay


class TermEstimator(K.CoalitionEstimator):
    """Use observed semester blocks from this programme, as in stage_2.ipynb."""
    def _generate_samples(self, instance, indices, category_mapping=None):
        cols = list(self.in_minmaxs.index[indices])
        if cols in TERMS:
            pool = self.data.loc[self.data.Course.eq(instance.iloc[0].Course), cols]
            values = pool.drop_duplicates().reset_index(drop=True)
            samples = instance.iloc[[0] * len(values)].reset_index(drop=True)
            samples[cols] = values
            return pd.concat([instance, samples], ignore_index=True)
        return super()._generate_samples(instance, indices, category_mapping)


class Journey:
    def __init__(self):
        self.pipe = P.AdvisorSystem(verbose=False)
        self.runs = list(_stages(self.pipe))
        self.ids = self.runs[0].raw.index
        self.outcomes = pd.read_csv(T.DATA_PATH, sep=";", usecols=["Target"]).Target
        for i, run in enumerate(self.runs):
            run.bands = self.pipe._compute_band_stats(run.scores, self.pipe.y_test)
            if not i:
                run.ciu = self.pipe.ciu_coal
                continue
            run.ciu = K.make_ciu(run.model, run.train, run.encoder, mode="observed")
            run.ciu.minmax_estimator = TermEstimator(
                run.ciu.predictor, run.ciu.in_minmaxs, 100, run.train.astype(float),
                max_samples=4000, mode="observed")

        # Use the very same course summaries and dependency rules for semester 2.
        # Project its six training columns onto the names expected by Bohdan's helpers.
        tr = self.runs[2].train
        projected = tr[["Course"] + TERMS[1]].rename(columns=dict(zip(TERMS[1], TERMS[0])))
        self.second_profiles = P.AdvisorSystem._build_course_profiles(
            SimpleNamespace(R_train_s2=projected))

    def encode(self, i, frame):
        run = self.runs[i]
        if i == 0:
            return self.pipe.encode_1b(frame)
        if i == 1:
            return self.pipe.encode_s2(frame)
        return T.apply_onehot(frame[run.raw.columns], run.encoder)[run.X.columns]

    @lru_cache(maxsize=80)
    def assess(self, sid, i, finances=None):
        run = self.runs[i]
        row = run.raw.loc[sid].copy()
        if finances is not None:
            row[list(MONEY)] = finances
        X = self.encode(i, row.to_frame().T)
        if finances is None:
            np.testing.assert_array_equal(X.values, run.X.loc[[sid]].values)
        stay = float(A.staying_score(run.model, X)[0])
        if i == 0:
            pos = self.ids.get_loc(sid) if finances is None else None
            factors = self.pipe.explain_factors(row, student_pos=pos)
            impacts = factors.set_index("feature").impact
            base = float(self.pipe.shap_test_1b.base_values[0])
            areas = self.pipe.explain_coalitions(row)
        else:
            sv = run.explainer(X)[:, :, list(run.model.classes_).index(A.OUTCOMES["stay"])]
            impacts = A.per_original_feature(sv).iloc[0]
            base = float(sv.base_values[0])
            areas = K.explain_coalitions(run.ciu, row, run.vocab)
        np.testing.assert_allclose(base + impacts.sum(), stay, atol=1e-7, rtol=0)
        np.testing.assert_allclose(areas.outval, stay, atol=1e-7, rtol=0)
        return Assessment(row, stay, base, impacts, areas.set_index("concept"))

    def drill(self, sid, i, group):
        if i == 0:
            return self.pipe.drill_down_coalition(self.runs[0].raw.loc[sid], group)
        run = self.runs[i]
        result = self.assess(sid, i)
        return K.drill_down(run.ciu, result.raw, run.vocab, group,
                            concept_res=result.areas.reset_index())

    def profile(self, sid, i):
        course = self.runs[0].raw.at[sid, "Course"]
        return self.pipe.course_profile(course) if not i else self.second_profiles[course]

    def proposed(self, sid, i):
        prof = self.profile(sid, i)
        if not prof.has_sem1_data:
            return None
        fields = TERMS[i]
        data = self.runs[i+1].train
        grades = data.loc[(data.Course == prof.course_code) & (data[fields[4]] > 0), fields[4]]
        # Encourage completing the full load. Do not target the lowest threshold crossing.
        grade = grades.median() if len(grades) else 12.0
        if i:
            grade = max(grade, self.runs[i].raw.at[sid, TERMS[0][4]])
        return Goal(prof.typical_enrolled, prof.typical_enrolled,
                    min(20., np.ceil(grade * 2) / 2))

    def semester_row(self, row, i, enrolled, passed, grade):
        """Generate only the next semester. Never approximate a completed semester."""
        prof = self.profile(row.name, i)
        if not prof.has_sem1_data:
            raise ValueError("Too few usable records for this programme")
        generated = self.pipe._build_s2_row(row, prof, enrolled, passed, grade)
        future = row.copy()
        for field, target in zip(TERMS[0], TERMS[i]):
            future[target] = generated[field]
        return future

    @lru_cache(maxsize=24)
    def goal_map(self, sid, i, finances, enrolled):
        row = self.assess(sid, i, finances).raw
        if i == 0:
            return self.pipe.simulate_sem1_grid(row, enrolled=enrolled)
        prof = self.profile(sid, i)
        grades = np.arange(10., prof.grade_max + .01, .5)
        passes = np.arange(1, enrolled + 1)
        candidates = [self.semester_row(row, i, enrolled, k, g)
                      for g in grades for k in passes]
        X = self.encode(2, pd.DataFrame(candidates).reset_index(drop=True))
        return dict(approved_vals=passes, grade_vals=grades,
                    score_grid=A.staying_score(self.runs[2].model, X).reshape(len(grades), -1))

    def simulate(self, row, i, n, passed, grade):
        if not i:
            return self.pipe.simulate_single_sem1(row, n, passed, grade)["score"]
        future = self.semester_row(row, i, n, passed, grade)
        return float(A.staying_score(self.runs[2].model, self.encode(2, future.to_frame().T))[0])


@lru_cache(maxsize=1)
def models():
    return Journey()


# Lightweight HTML inside ordinary widgets keeps all explanations in the same view.
STYLE = """
<style>
.sj {font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
 color:#163349;white-space:normal;background:#fff;padding:6px 10px;box-sizing:border-box}
.sj * {box-sizing:border-box}
.sj .strip {background:#15364e;color:#fff;padding:14px 18px;border-radius:9px}
.sj .eyebrow {font-size:11px;letter-spacing:1.5px;font-weight:700;text-transform:uppercase}
.sj .row {display:flex;gap:10px;flex-wrap:wrap;margin:6px 0}
.sj .card {flex:1 1 145px;padding:10px 13px;border:1px solid #d6e4eb;border-radius:9px;background:#f6f9fc}
.sj .big {font-size:22px;font-weight:650;line-height:1.35}
.sj .heading {font-size:16px;font-weight:650;margin:12px 0 5px}
.sj .muted {font-size:12.5px;color:#496477;line-height:1.5;margin:5px 0}
.sj .note {padding:11px 14px;background:#edf7f6;border-left:4px solid #137d78;margin:7px 0}
.sj .amber {background:#fff6df;border-left-color:#c48121}
.sj table {border-collapse:collapse;width:100%;font-size:13px;color:#173449;margin:4px 0 8px}
.sj td,.sj th {padding:6px 9px;text-align:right;border-bottom:1px solid #e1e9ef;vertical-align:middle}
.sj td:first-child,.sj th:first-child {text-align:left}
.sj th {background:#edf3f7;font-weight:600;color:#304c60}
.sj tr:nth-child(even) {background:#f8fafc}
.sj summary {cursor:pointer;font-weight:600;color:#146584;padding:6px 0}
.sj .rail {height:12px;min-width:80px;background:#e1e9ef;border-radius:3px;position:relative}
.sj .fill {height:100%;border-radius:3px;position:absolute;top:0}
.sj .goal td,.sj .goal th {padding:5px;text-align:center;border:2px solid white;font-variant-numeric:tabular-nums}
</style>
"""
GREEN, RED = "#14775b", "#b23832"


def box(body):
    return '<div class="sj">' + body + '</div>'


def heading(s):
    return f'<div class="heading">{s}</div>'


def note(s, warning=False):
    return f'<div class="note{" amber" if warning else ""}">{s}</div>'


def small(s):
    return f'<div class="muted">{s}</div>'


def card(title, body, color="#163349"):
    return (f'<div class="card"><div class="eyebrow">{title}</div>'
            f'<div class="big" style="color:{color}">{body}</div></div>')


def cards(*items):
    return '<div class="row">' + "".join(items) + '</div>'


def table(headers, rows):
    head = "".join(f"<th>{v}</th>" for v in headers)
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
    return f'<div style="overflow:auto"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def points(x):
    if pd.isna(x):
        return "Unavailable"
    color = GREEN if x >= 0 else RED
    return f'<b style="color:{color}">{100*x:+.2f}</b>'


def decoded(row, field):
    return escape(A.decode(field, row[field], max_len=70))


def programme(code):
    # The schedule is displayed separately in the student header.
    return A.decode("Course", code, max_len=70).removesuffix(" (evening attendance)")


def profile_html(s):
    rows = [(label(f), decoded(s.raw, f)) for f in s.raw.index
            if f not in T.SEM1_FEATURES and f not in T.SEM2_FEATURES]
    return ("<details><summary>View enrollment record</summary>" +
            table(["Enrollment field", "Recorded value"], rows) + "</details>")


def term_values(raw, term):
    return raw[TERMS[term-1]].to_numpy(float)


def academic_trend(raw):
    a, b = (term_values(raw, j) for j in (1, 2))
    if min(a[1], b[1]) <= 0:
        return "At least one term has zero recorded enrollment. Verify the record before comparing performance."
    rate = b[3]/b[1] - a[3]/a[1]
    grade = b[4] - a[4]
    if min(a[4], b[4]) <= 0:
        trend = "improved" if rate > 0 else "declined" if rate < 0 else "was unchanged"
        return (f"The pass rate {trend} ({a[3]/a[1]:.0%} to {b[3]/b[1]:.0%}). "
                "A recorded zero grade may reflect no passes. Check the record before interpreting it.")
    if np.isclose(rate, 0) and abs(grade) < .005:
        trend = "were stable"
    elif min(rate, grade) >= 0:
        trend = "improved"
    elif max(rate, grade) <= 0:
        trend = "declined"
    else:
        trend = "were mixed"
    return (f"Academic results {trend}. The pass rate went from {a[3]/a[1]:.0%} to "
            f"{b[3]/b[1]:.0%} and the grade from {a[4]:.2f} to {b[4]:.2f}/20.")


def target_checks(raw, term, target):
    _, n, _, passed, grade, _ = term_values(raw, term)
    if not target or not n:
        return None
    return (passed >= target.passed, grade >= target.grade)


def results_html(raw, i, goals):
    if not i:
        return ""
    rows = []
    for t in range(1, i+1):
        vals = term_values(raw, t)
        target = goals.get(t)
        checks = target_checks(raw, t, target)
        for k, metric, actual in [(0, "Units passed", f"{int(vals[3])} / {int(vals[1])}"),
                                  (1, "Grade", f"{vals[4]:.2f} / 20")]:
            planned = "No target"
            status = "Unassessed"
            if target:
                planned = (f"≥ {target.passed} of {target.enrolled} planned" if k == 0
                           else f"≥ {target.grade:g} / 20")
                if checks:
                    status = (f'<b style="color:{GREEN}">Achieved</b>' if checks[k]
                              else f'<b style="color:{RED}">Below target</b>')
                    if k == 0 and target.enrolled != vals[1]:
                        status += " (load changed)"
            rows.append((f"S{t} · {metric}", planned, actual, status))
    records = [term_values(raw, t) for t in range(1, i+1)]
    detail = table(["Recorded field", *NAMES[1:i+1]],
                   [(name, *(f"{r[k]:.2f}" if k == 4 else int(r[k]) for r in records))
                    for k, name in enumerate(TERM_LABELS)])
    return (heading("Academic results and saved goals") +
            table(["Measure", "Planning target", "Recorded", "Status"], rows) +
            small("Pass targets use unit counts. Comparisons use the stored grade before rounding.") +
            "<details><summary>All six recorded measures per term</summary>" + detail + "</details>")


def changes(history, goals):
    s, i = history[-1], len(history)-1
    if not i:
        return ""
    old = history[-2]
    _, n, _, passed, grade, _ = term_values(s.raw, i)
    text = f"Semester {i} recorded {int(passed)} of {int(n)} units passed and a grade of {grade:.2f}/20. "
    checks = target_checks(s.raw, i, goals.get(i))
    if checks:
        text += ("Both goals were met. " if all(checks) else
                 "Neither target was reached. " if not any(checks) else
                 "Only the pass target was met. " if checks[0] else "Only the grade target was met. ")
    if i == 2:
        text += academic_trend(s.raw) + " "
    block = s.impacts[TERMS[i-1]].sum()
    if abs(block) < .005:
        text += "The new results make little net difference to the current staying score. "
    else:
        way = "support staying" if block > 0 else "weigh against staying"
        text += f"The new results {way} in this model ({block*100:+.1f} points). "
    if all(h.impacts[FEE] <= -.02 for h in history):
        text += "Tuition status still weighs against staying. Verify the current position. "
    text += (f"The dropout score moved from {old.drop:.1%} to {s.drop:.1%} "
             f"({100*(s.drop-old.drop):+.1f} points).")
    return (note(text) + small("Each stage uses a separate model. Score changes also reflect the different models and their reference scores."))


def support(s, i):
    row = s.raw
    money = s.areas.loc[FIN_GROUP]
    leads = []
    if not row[FEE] or row[DEBT]:
        leads.append("Verify the fee and debt entries. If payment is difficult, offer a finance referral or ask about a payment plan.")
    if not row[GRANT] and s.impacts[GRANT] < -.01:
        leads.append("Check scholarship eligibility if the student would like help.")
    student = "Ask which study routines are working and agree on a manageable workload."
    if i:
        _, n, _, passed, grade, _ = term_values(row, i)
        if not n:
            leads.append("Check whether the course has usable enrollment records.")
        elif passed < n or grade < 12:
            student = "Ask about missed assessments and choose one study or attendance goal together."
            leads.append("Offer tutoring or a discussion about assessment arrangements if useful.")
        else:
            student = "Ask what helped the student complete the workload and what support would help sustain it."
    if not leads:
        leads.append("Offer a check-in and ask about any barriers the record may miss.")
    pressure = s.areas[(s.areas.CU < .5) & (s.areas.CI >= .10)].sort_values("CI", ascending=False)
    focus = ", ".join(label(g) for g in pressure.index[:3]) or "No large area in the lower half of its tested range"
    finance = (f"The financial group spans {100*money.CI:.1f} score points. "
               f"The current setting sits {money.CU:.0%} of the way up that range."
               if money.CI > 1e-9 else "Tested financial combinations give the same score.")
    return (heading("What to discuss") + f"<b>Areas to understand</b> · {focus}<br>" +
            small(finance) + f"<b>University support</b> · {' '.join(leads)}<br>"
            f"<b>Student choices</b> · {student}<br>"
            + small("Background, prior qualifications and completed results are context only. "
                    "The areas above span at least 10 staying points with current utility below halfway."))


def drivers(s):
    panels = []
    for side, title, color in [(1, "Supports staying", GREEN), (-1, "Weighs against staying", RED)]:
        top = (s.impacts * side).loc[lambda x: x > .00001].nlargest(3)
        lines = [f'{points(s.impacts[c])} &nbsp; {label(c)} · {decoded(s.raw,c)}' for c in top.index]
        panels.append(f'<div class="card" style="flex-basis:250px"><b style="color:{color}">{title}</b><br>'
                      + "<br>".join(lines or ["No material contribution"]) + "</div>")
    return heading("Strongest contributions to staying · score points") + cards(*panels)


def explain_html(s):
    order = s.impacts.abs().sort_values(ascending=False)
    rows = []
    for c in order.index:
        v = s.impacts[c]
        w = 50*abs(v)/max(order.max(), 1e-9)
        left = 50 if v >= 0 else 50-w
        color = GREEN if v >= 0 else RED
        bar = (f'<div class="rail"><div style="position:absolute;left:50%;border-left:1px solid #536473;height:100%"></div>'
               f'<div class="fill" style="left:{left}%;background:{color};width:{w}%"></div></div>')
        rows.append((label(c), decoded(s.raw,c), bar, points(v)))
    headers = ["SHAP factor", "Value", "Against   |   For staying", "Points"]
    area_rows = []
    for group, r in s.areas.sort_values("CI", ascending=False).iterrows():
        bar = (f'<div class="rail"><div class="fill" style="background:#b8cad7;width:{100*r.CI}%;left:0"></div>'
               f'<div class="fill" style="background:#197d81;width:{100*r.CI*r.CU}%;left:0"></div></div>')
        area_rows.append((label(group), bar, f"{100*r.CI:.1f}", utility(r), f"{r.ymin:.1%} to {r.ymax:.1%}"))
    return (heading("Why this score?") +
            small(f"Model reference {s.base:.2%} plus all signed SHAP contributions "
                  f"({100*s.impacts.sum():+.2f} points) gives {s.stay:.2%} staying. "
                  "Green raises the score. Red lowers it.") +
            table(headers,rows[:7]) + "<details><summary>Remaining contributions</summary>" +
            table(headers,rows[7:]) + "</details>" +
            heading("Which areas matter here?") +
            small("Contextual importance (CI) measures the span in staying points. The teal fill shows current utility (CU) "
                  "within that span, from least to most favourable. A wide span can include both gains and losses.") +
            table(["CIU group","Current / span","CI (pts)","CU","Staying range"],area_rows) +
            small("Groups use combinations observed in training. Semester records use this programme. "
                  "Combinations across groups may still be unrealistic. Group ranges do not add up."))


def utility(r):
    return f"{r.CU:.0%}" if r.CI > 1e-9 else "Flat"


def drill_html(model, sid, i, group, s):
    fields = model.runs[i].vocab[group]
    if group in NAMES or "Course" in fields:
        return (small("These fields were varied together for CIU to preserve dependencies. "
                      "Individual SHAP contributions below describe the recorded values.") +
                table(["Within this group","Value","Staying points"],
                      [(label(f),decoded(s.raw,f),points(s.impacts[f])) for f in fields]))
    dd = model.drill(sid,i,group)
    return (small("Each row varies one field in isolation. This sensitivity check can include infeasible combinations.") +
            table(["Field","Value","CI (pts)","CU","Staying range"],
                  [(label(r.raw_feature),r.value,f"{r.CI*100:.1f}",utility(r),f"{r.ymin:.1%} to {r.ymax:.1%}")
                   for _,r in dd.sort_values("CI", ascending=False).iterrows()]))


def comparison(history, names, force=()):
    impacts = pd.concat([h.impacts for h in history],axis=1)
    important = list(impacts.abs().max(axis=1).nlargest(8).index)
    important += [c for c in force if c not in important]
    area_rows = []
    for group in history[-1].areas.index:
        cells = []
        for h in history:
            if group not in h.areas.index:
                cells.append("Unavailable")
            else:
                r = h.areas.loc[group]
                cells.append(f"{r.CI*100:.1f} / {utility(r)}")
        area_rows.append((label(group),*cells))
    return (heading("SHAP · contribution to staying in points") +
            table(["Factor", *names],[(label(c),*(points(v) for v in impacts.loc[c])) for c in important]) +
            heading("CIU · importance in points / utility") +
            table(["Area", *names],area_rows) +
            small("Higher utility is more favourable within the alternatives tested at that stage. Flat means no observed change."))


def signals(history):
    if len(history)<2:
        return ""
    old, new = history[-2:]
    negative = set(old.impacts[old.impacts <= -.02].index)
    positive = set(old.impacts[old.impacts >= .02].index)
    risks = list(new.impacts[new.impacts <= -.02].sort_values().index)
    help_now = list(new.impacts[new.impacts >= .02].sort_values(ascending=False).index)
    group = (new.areas.CI - old.areas.CI).abs().idxmax()
    before, after = old.areas.loc[group], new.areas.loc[group]
    span_change = (f"Among shared areas, {label(group).lower()} had the largest change in score range "
                   f"({100*before.CI:.1f} to {100*after.CI:.1f} points). "
                   f"Its utility went from {utility(before)} to {utility(after)}.")
    def names(keys):
        return ", ".join(label(k) for k in keys[:3]) or "None above threshold"
    return (heading("Signals since the previous stage") +
            f"<b>Still weighing against staying</b> · {names([c for c in risks if c in negative])}<br>"
            f"<b>New concerns</b> · {names([c for c in risks if c not in negative])}<br>"
            f"<b>New positive signals</b> · {names([c for c in help_now if c not in positive])}" +
            small("Shows up to three signals per group with an impact of at least two score points. These are model associations.") +
            note(span_change))


def trend_chart(history):
    import base64
    from io import BytesIO
    from matplotlib.figure import Figure
    fig = Figure(figsize=(7.8, 2.25), dpi=120, layout="constrained")
    ax = fig.subplots()
    x = range(len(history))
    y = [h.drop*100 for h in history]
    ax.plot(x, y, color="#166e87", marker="o", linewidth=2.6, markersize=8)
    for k,val in enumerate(y):
        ax.annotate(f"{val:.1f}%", (k,val), xytext=(0, 10 if val < 83 else -19),
                    textcoords="offset points", ha="center", color="#15364e", weight="bold")
    ax.set(xticks=list(x),xticklabels=NAMES[:len(history)],ylim=(0,100),xlim=(-.24,len(history)-.76),
           yticks=[0,25,50,75,100],ylabel="Dropout score (%)")
    ax.spines[:].set_visible(False)
    ax.grid(axis="y",color="#e0e8ec")
    ax.tick_params(length=0,labelsize=9,colors="#335166")
    buf = BytesIO()
    fig.savefig(buf,format="png")
    data = base64.b64encode(buf.getvalue()).decode()
    return f'<img alt="Dropout scores by stage" style="width:100%;max-width:850px" src="data:image/png;base64,{data}">'


def score_table(history, names):
    return table(["Profile", "Staying", "Dropout", "Risk group"],
                 [(n, f"{h.stay:.2%}", f"{h.drop:.2%}", str(A.risk_level(h.stay)).title())
                  for n,h in zip(names,history)])


def map_html(grid, passed, grade):
    # Render Bohdan's score grid with exact scores instead of a "SAFE" threshold.
    rows = []
    for g,line in reversed(list(zip(grid["grade_vals"],grid["score_grid"]))):
        cells = [f"<td><b>{g:.1f}</b></td>"]
        for k, score in zip(grid["approved_vals"],line):
            bg = P.RISK_META[str(A.risk_level(score))]["bg"]
            border = "box-shadow:inset 0 0 0 3px #12527a" if k==passed and g==grade else ""
            cells.append(f'<td style="background:{bg};{border}">{1-score:.1%}</td>')
        rows.append("<tr>"+"".join(cells)+"</tr>")
    head = "".join(f"<th>{k}</th>" for k in grid["approved_vals"])
    return (heading("Goal map · projected dropout score") +
            small("Columns show units passed. Rows show average grade. Pink indicates high risk, yellow medium and green low. "
                  "The outline marks your selection when it falls on this grid. Higher grades can produce different risk groups.") +
            f'<div style="overflow:auto"><table class="goal"><tr><th>Grade / passes</th>{head}</tr>{"".join(rows)}</table></div>')


def row_widgets(*items):
    return W.Box(items, layout=W.Layout(display="flex", flex_flow="row wrap", align_items="center"))


def html_widget(value=""):
    return W.HTML(value=box(value), layout=W.Layout(width="100%", margin="0"))


class Dashboard:
    """Keep navigation, unsaved alternatives and per-student goals separate."""
    def __init__(self, model):
        self.model = model
        self.saved = {}
        ids = [*DEMO, *sorted(set(model.ids)-set(DEMO))]
        options = [(f"{'★ ' if k in DEMO else ''}{k} · " +
                    programme(model.runs[0].raw.at[k,"Course"]), int(k)) for k in ids]
        self.student = W.Dropdown(options=options, description="Student", layout=W.Layout(width="335px"))
        self.stage = W.Dropdown(description="Stage", options=[("1B · Enrollment",0),
            ("2 · After semester 1",1),("3 · After semester 2",2)], layout=W.Layout(width="265px"))
        self.back = W.Button(description="Previous stage", icon="chevron-left")
        self.forward = W.Button(description="Fast-forward to next semester", icon="forward",
                                button_style="primary", layout=W.Layout(width="252px"))
        self.reset = W.Button(description="Reset journey", icon="undo", tooltip="Clear this student's goals and return to enrollment")
        self.mode = W.ToggleButtons(options=["Recorded journey","What-if scenario"], button_style="info")
        self.header, self.content = html_widget(), html_widget()
        self.student.observe(self._switch,"value")
        self.stage.observe(self._move,"value")
        self.mode.observe(self._mode,"value")
        self.back.on_click(lambda _: self._goto(self.i-1))
        self.forward.on_click(lambda _: self._goto(self.i+1))
        self.reset.on_click(self._reset)
        self.busy = False
        self.view = W.VBox([
            W.HTML(STYLE + box('<div class="strip"><div class="eyebrow">Student support &nbsp; / &nbsp; Adviser workspace</div>'
                               '<div class="big">Academic journey</div></div>')),
            row_widgets(self.student, self.stage),
            row_widgets(self.back,self.forward,self.reset),
            self.header, self.mode, self.content,
        ], layout=W.Layout(width="100%", max_width="1040px"))
        self._goto(0)

    def _reset(self, _):
        self.saved.pop(self.sid, None)
        self._goto(0)

    def _switch(self, _):
        self._goto(0)

    def _move(self, change):
        if not self.busy:
            self._goto(change.new)

    def _goto(self, i):
        if not 0 <= i <= 2:
            return
        self.busy = True
        try:
            self.stage.value = self.i = i
            self.sid = self.student.value
            self.goals = self.saved.setdefault(self.sid,{})
            self.mode.index = 0
            self.back.disabled = i == 0
            self.forward.disabled = i == 2
            self.history = [self.model.assess(self.sid,j) for j in range(i+1)]
            s = self.history[-1]
            level = str(A.risk_level(s.stay))
            stats = self.model.runs[i].bands[level]
            delta = (f"{100*(s.drop-self.history[-2].drop):+.2f} pts" if i else "First visit")
            self.header.value = box(
                f'<b>Record {self.sid} · {NAMES[i]}</b> &nbsp; {escape(programme(s.raw.Course))} · '
                f'{decoded(s.raw,"Daytime/evening attendance")} · Age at enrollment {int(s.raw["Age at enrollment"])}' +
                cards(card("Dropout", f"{s.drop:.2%}"), card("Staying", f"{s.stay:.2%}"),
                      card("Risk group",level.title(),P.RISK_META[level]["color"]),card("Δ dropout",delta)) +
                small(f"Recorded profile · Model scores are uncalibrated. In this group, {stats['dropout_rate']:.0%} "
                      f"of {stats['n']} held-out students dropped out. Staying includes enrolled students and graduates."))
        finally:
            self.busy = False
        self._mode()

    def _mode(self, *_):
        if self.busy:
            return
        self.content = self._scenario() if self.mode.index else self._recorded()
        self.view.children = (*self.view.children[:-1], self.content)

    def _recorded(self):
        i, s = self.i, self.history[-1]
        brief = (changes(self.history,self.goals) +
                 " &nbsp; · &nbsp; ".join(f"{label(c)} <b>{decoded(s.raw,c)}</b>" for c in MONEY) +
                 small("Financial fields are one snapshot. Their timing and any support received are unknown.") +
                 results_html(s.raw,i,self.goals) + support(s,i) + drivers(s) + profile_html(s))
        if i < 2:
            target = self.goals.get(i+1)
            brief += note(f"Semester {i+1} goal saved · {target.passed}/{target.enrolled} units and ≥ {target.grade:g}/20."
                          if target else "Open What-if scenario to explore financial support and save a semester goal.")
        else:
            brief += note("Open Progress and goals for the full comparison and optional final outcome.")
        self.group = W.Dropdown(options=[(label(k),k) for k in s.areas.index], description="Inspect area",
                                layout=W.Layout(width="360px"), style={"description_width":"initial"})
        self.detail = html_widget()
        def drill(*_):
            self.detail.value = box(drill_html(self.model,self.sid,i,self.group.value,s))
        self.group.observe(drill,"value")
        drill()
        why = W.VBox([html_widget(explain_html(s)), self.group, self.detail])
        progress = heading("Recorded journey so far") + score_table(self.history,NAMES[:i+1])
        if i:
            progress += (trend_chart(self.history) + changes(self.history,self.goals) +
                         results_html(s.raw,i,self.goals) + signals(self.history) +
                         comparison(self.history,NAMES[:i+1],[t[k] for t in TERMS[:i] for k in (3,4)]))
        else:
            progress += small("Advance to reveal the next record and compare explanations.")
        journey = W.VBox([html_widget(progress)])
        self.reveal = None
        if i == 2:
            self.reveal = W.Button(description="Reveal final outcome",icon="eye",layout=W.Layout(width="210px"))
            outcome = html_widget()
            def reveal(_):
                actual = self.model.outcomes.at[self.sid]
                predicted = "Dropout" if s.drop > .5 else "Non-dropout"
                match = (actual=="Dropout") == (s.drop > .5)
                outcome.value = box(note(f"<b>Dataset outcome · {escape(actual)}</b><br>"
                    f"Final model class at the 50% cutoff · {predicted}. "
                    f"{'Matches' if match else 'Does not match'} the recorded binary label. "
                    "The record contains no intervention history.",not match))
                self.reveal.disabled = True
            self.reveal.on_click(reveal)
            journey.children = (html_widget(small("Reveal the label only after reviewing the assessment.")),
                                self.reveal,outcome,*journey.children)
        self.tabs = W.Tab(children=[html_widget(brief),why,journey])
        self.tabs.titles = ("Briefing","SHAP and CIU","Progress and goals")
        return self.tabs


    def _scenario(self):
        s, i = self.history[-1], self.i
        self.fin = {c: W.Checkbox(value=bool(s.raw[c]), description=label(c),
                                  indent=False,layout=W.Layout(width="185px")) for c in MONEY}
        restore = W.Button(description="Restore finances",icon="undo")
        self.finance_view = html_widget()
        intro = html_widget(note("Hypothetical only · The header always shows the recorded assessment. "
            "Changes here also apply to the goal map. Switching modes or stages discards edits. "
            "Only saved academic targets carry forward.",True) +
            small("A payment arrangement can be discussed. Tick tuition up to date only to model that specific status. "
                  "Changes in a score do not establish the effect of support."))
        finance = W.VBox([row_widgets(*self.fin.values(),restore),self.finance_view])
        self.goal_view = html_widget()
        self.save = None
        children = [finance]
        if i < 2:
            self.proposal = self.model.proposed(self.sid,i)
            if self.proposal:
                target = self.goals.get(i+1,self.proposal)
                prof = self.model.profile(self.sid,i)
                def slider(cls, name, value, lo, hi, step=1):
                    return cls(description=name, value=value, min=lo, max=hi, step=step,
                               continuous_update=False, layout=W.Layout(width="260px"),
                               style={"description_width":"initial"})
                self.enrolled = slider(W.IntSlider,"Enrolled",target.enrolled,1,max(12,prof.max_enrolled))
                self.passed = slider(W.IntSlider,"Passed",target.passed,0,target.enrolled)
                self.grade = slider(W.FloatSlider,"Grade /20",target.grade,10.,20.,.5)
                self.save = W.Button(description=f"Save semester {i+1} goal",button_style="success",
                                     icon="check",layout=W.Layout(width="210px"))
                suggest = W.Button(description="Use proposed goal",icon="refresh", layout=W.Layout(width="185px"))
                self.saved_text = html_widget()
                self.save.on_click(self._save)
                suggest.on_click(lambda _: self._set_target(self.proposal))
                for control in (self.enrolled,self.passed,self.grade):
                    control.observe(self._update_plan, "value")
                plan = W.VBox([html_widget(small(
                    "Proposed goal uses the typical full programme load and median positive grade, rounded up. "
                    "For semester 2 it also aims to maintain the previous grade. Agree on a realistic target together. "
                    "These are planning examples, with no guarantee of continuing.")),
                    row_widgets(self.enrolled,self.passed,self.grade),
                    row_widgets(self.save,suggest), self.saved_text,self.goal_view])
                self._show_saved()
            else:
                plan = html_widget(note("This programme has too few usable semester records for a reliable map. "
                    "Verify the reporting conventions with the department. Recorded progression remains available.",True))
            children.append(plan)
        restore.on_click(self._restore)
        for control in self.fin.values():
            control.observe(self._update_finance,"value")
        self._update_finance()
        self.tabs = W.Tab(children=children)
        self.tabs.titles = ("Financial what-if",f"Semester {i+1} goal") if i < 2 else ("Financial what-if",)
        return W.VBox([intro,self.tabs])

    def _restore(self, _):
        self.busy = True
        try:
            for c,w in self.fin.items():
                w.value = bool(self.history[-1].raw[c])
        finally:
            self.busy = False
        self._update_finance()

    def _update_finance(self, *_):
        if self.busy:
            return
        original = self.history[-1]
        self.settings = tuple(int(w.value) for w in self.fin.values())
        changed = [label(c) for c,v in zip(MONEY,self.settings) if v!=original.raw[c]]
        self.scenario = self.model.assess(self.sid,self.i,self.settings) if changed else original
        pair = [original,self.scenario]
        names = ("Recorded","Hypothetical")
        delta = 100*(self.scenario.drop-original.drop)
        self.finance_view.value = box(
            note(f"Dropout score change <b>{delta:+.2f} points</b> · "
                 + ("Changed " + ", ".join(changed) if changed else "Same financial settings as the record.")) +
            score_table(pair,names) + comparison(pair,names,MONEY))
        if self.save is not None:
            self._update_plan()

    def _show_saved(self):
        g = self.goals.get(self.i+1)
        self.saved_text.value = box(small(
            f"Saved for record {self.sid} · pass at least {g.passed} of {g.enrolled} planned units "
            f"and average ≥ {g.grade:g}/20. Save again to replace. Only academic targets are stored."
            if g else "No target saved yet. Goals stay in this session until you reset this student's journey."))

    def _save(self, _):
        self.goals[self.i+1] = Goal(self.enrolled.value,self.passed.value,self.grade.value)
        self._show_saved()

    def _set_target(self, goal):
        self.busy = True
        try:
            self.enrolled.value = self.passed.max = goal.enrolled
            self.passed.value = goal.passed
            self.grade.value = goal.grade
        finally:
            self.busy = False
        self._update_plan()

    def _update_plan(self, *_):
        if self.busy:
            return
        n = self.enrolled.value
        self.busy = True
        try:
            self.passed.max = n
        finally:
            self.busy = False
        k = self.passed.value
        self.grade.disabled = self.save.disabled = k == 0
        g = self.grade.value if k else 0.
        i = self.i
        prof = self.model.profile(self.sid,i)
        stay = self.model.simulate(self.scenario.raw,i,n,k,g)
        grid = self.model.goal_map(self.sid,i,self.settings,n)
        caution = ""
        if n < prof.min_enrolled or n > prof.max_enrolled or g > prof.grade_max:
            caution = note("Outside the typical programme range. Treat this estimate with extra caution.",True)
        if not k:
            caution += note("Zero passes sets the simulated grade to zero. Choose a positive target to save.",True)
        if prof.small_sample:
            caution += small("Small programme sample. Estimates may be unstable.")
        edits = [label(f) for f in MONEY if self.scenario.raw[f] != self.history[-1].raw[f]]
        context = "Financial changes · " + ", ".join(edits) if edits else "Recorded financial settings"
        if i:
            context += ". All six recorded semester 1 fields stay fixed"
        self.goal_view.value = box(
            heading(f"Hypothetical semester {i+1} · {k}/{n} passed at {g:g}/20") +
            small(context + ". Credits, evaluations and units without evaluations are estimated from programme data.") +
            cards(card("Projected dropout",f"{1-stay:.2%}"),
                  card("Projected staying",f"{stay:.2%}"),
                  card("Projected risk",str(A.risk_level(stay)).title())) +
            caution + map_html(grid,k,g))

