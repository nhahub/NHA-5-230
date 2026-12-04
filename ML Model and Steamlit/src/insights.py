"""Per-prediction insights + recommendations (EN / AR).

Recommendations are *model-based what-ifs*: we change one habit at a time on the
person's own inputs, re-run the trained model, and rank by predicted gain.
They describe associations in the survey data, not guaranteed causal effects.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LANGS = ("English", "العربية")

# key -> (icon, goodness direction, population label)
# Each lever: condition(row)->bool, change(row)->dict, texts per language
def _levers():
    return [
        dict(key="sleep", icon="🛌", when=lambda r: r["sleep_hours"] < 7.5,
             change=lambda r: {"sleep_hours": 7.5},
             en=("Sleep about 7.5 hours", lambda r: f"You sleep {r['sleep_hours']:g} h. Moving toward 7.5 h is linked to a higher score."),
             ar=("نام حوالي 7.5 ساعة", lambda r: f"بتنام {r['sleep_hours']:g} ساعة. لو قربت من 7.5 ساعة النتيجة المتوقعة بتزيد.")),
        dict(key="stress", icon="🧘", when=lambda r: r["stress_level"] >= 4,
             change=lambda r: {"stress_level": max(1, r["stress_level"] - 2)},
             en=("Bring stress down by 2 points", lambda r: f"Stress is {r['stress_level']}/9. Short breaks, workload triage and walking are the usual levers."),
             ar=("قلل التوتر درجتين", lambda r: f"التوتر عندك {r['stress_level']}/9. فواصل قصيرة وترتيب الأولويات والمشي بيساعدوا.")),
        dict(key="burnout", icon="🔥", when=lambda r: r["days_feeling_burnout_per_month"] >= 3,
             change=lambda r: {"days_feeling_burnout_per_month": max(0, r["days_feeling_burnout_per_month"] - 3)},
             en=("Cut burnout days by 3 a month", lambda r: f"{r['days_feeling_burnout_per_month']} burnout days/month. Protect one full recovery day a week."),
             ar=("قلل أيام الإرهاق 3 أيام في الشهر", lambda r: f"عندك {r['days_feeling_burnout_per_month']} يوم إرهاق في الشهر. خصص يوم راحة كامل كل أسبوع.")),
        dict(key="notifications", icon="🔔", when=lambda r: r["number_of_notifications"] > 60,
             change=lambda r: {"number_of_notifications": 40},
             en=("Batch notifications to ~40/day", lambda r: f"{r['number_of_notifications']} notifications/day. Mute non-essential apps and check them in batches."),
             ar=("قلل الإشعارات لحوالي 40 في اليوم", lambda r: f"{r['number_of_notifications']} إشعار في اليوم. اكتم التطبيقات غير المهمة وراجعها على دفعات.")),
        dict(key="social", icon="📱", when=lambda r: r["daily_social_media_time"] > 2.5,
             change=lambda r: {"daily_social_media_time": 1.5},
             en=("Trim social media to ~1.5 h", lambda r: f"{r['daily_social_media_time']:g} h/day on social media. Use app timers or a scheduled slot."),
             ar=("قلل السوشيال ميديا لحوالي ساعة ونص", lambda r: f"{r['daily_social_media_time']:g} ساعة يوميًا على السوشيال. استخدم مؤقت للتطبيقات أو وقت محدد.")),
        dict(key="screen", icon="🌙", when=lambda r: r["screen_time_before_sleep"] >= 1,
             change=lambda r: {"screen_time_before_sleep": 0},
             en=("No screens before sleep", lambda r: f"{r['screen_time_before_sleep']} h of screen time before bed. Try a 30–60 min screen-free wind-down."),
             ar=("بلاش شاشات قبل النوم", lambda r: f"{r['screen_time_before_sleep']} ساعة شاشة قبل النوم. جرب نص ساعة لساعة من غير شاشات.")),
        dict(key="offline", icon="🌿", when=lambda r: r["weekly_offline_hours"] < 18,
             change=lambda r: {"weekly_offline_hours": min(31, r["weekly_offline_hours"] + 4)},
             en=("Add 4 offline hours a week", lambda r: f"{r['weekly_offline_hours']} offline h/week. Block time for sport, family or hobbies without a phone."),
             ar=("زوّد 4 ساعات أوفلاين في الأسبوع", lambda r: f"{r['weekly_offline_hours']} ساعة أوفلاين في الأسبوع. احجز وقت للرياضة أو العيلة أو هواية من غير موبايل.")),
        dict(key="focus", icon="🎯", when=lambda r: not r["uses_focus_apps"],
             change=lambda r: {"uses_focus_apps": 1},
             en=("Start using a focus app", lambda r: "People who use focus apps score a bit higher on average."),
             ar=("استخدم تطبيق تركيز", lambda r: "الناس اللي بتستخدم تطبيقات التركيز متوسط نتيجتهم أعلى شوية.")),
        dict(key="wellbeing", icon="🛡️", when=lambda r: not r["has_digital_wellbeing_enabled"],
             change=lambda r: {"has_digital_wellbeing_enabled": 1},
             en=("Turn on Digital Wellbeing", lambda r: "Screen-time limits and focus modes make the habits above easier to keep."),
             ar=("فعّل Digital Wellbeing", lambda r: "حدود وقت الشاشة وأوضاع التركيز بتسهل عليك الالتزام.")),
        dict(key="breaks", icon="☕", when=lambda r: r["breaks_during_work"] < 4,
             change=lambda r: {"breaks_during_work": 4},
             en=("Take ~4 short breaks a day", lambda r: f"{r['breaks_during_work']} breaks/day. Try a 5-minute break every 90 minutes."),
             ar=("خد حوالي 4 فواصل قصيرة يوميًا", lambda r: f"{r['breaks_during_work']} فواصل يوميًا. جرب 5 دقائق راحة كل ساعة ونص.")),
        dict(key="work", icon="⏱️", when=lambda r: r["work_hours_per_day"] > 9,
             change=lambda r: {"work_hours_per_day": 8.5},
             en=("Keep work close to 8 h", lambda r: f"{r['work_hours_per_day']:g} work hours/day. Long days tend to pair with lower scores."),
             ar=("خلي الشغل قريب من 8 ساعات", lambda r: f"{r['work_hours_per_day']:g} ساعة شغل يوميًا. الأيام الطويلة غالبًا مرتبطة بنتيجة أقل.")),
        dict(key="coffee", icon="🫖", when=lambda r: r["coffee_consumption_per_day"] > 3,
             change=lambda r: {"coffee_consumption_per_day": 2},
             en=("Ease coffee to ~2 cups", lambda r: f"{r['coffee_consumption_per_day']} cups/day. Moving to ~2 may help sleep and stress."),
             ar=("قلل القهوة لحوالي كوبين", lambda r: f"{r['coffee_consumption_per_day']} أكواب يوميًا. التقليل لكوبين ممكن يحسن النوم والتوتر.")),
        dict(key="satisfaction", icon="💼", when=lambda r: r["job_satisfaction_score"] < 7,
             change=lambda r: {"job_satisfaction_score": 8},
             en=("Work on job satisfaction", lambda r: f"Satisfaction is {r['job_satisfaction_score']}/9. Talk about role fit, recognition or workload."),
             ar=("اشتغل على رضاك عن الشغل", lambda r: f"الرضا {r['job_satisfaction_score']}/9. اتكلم عن مناسبة الدور والتقدير وحجم الشغل.")),
    ]


# Composite 0-100 scores for the radar (higher = healthier)
def _clip01(x): return float(np.clip(x, 0, 1))

def composites(r: dict) -> dict:
    return {
        "sleep": 100 * _clip01(1 - abs(r["sleep_hours"] - 7.8) / 3.5),
        "calm": 100 * _clip01(1 - (r["stress_level"] - 1) / 8),
        "energy": 100 * _clip01(1 - r["days_feeling_burnout_per_month"] / 15),
        "focus": 100 * _clip01(1 - (r["number_of_notifications"] / 200 * 0.5 + r["daily_social_media_time"] / 10 * 0.5)),
        "recovery": 100 * _clip01((r["weekly_offline_hours"] / 25 + r["breaks_during_work"] / 6) / 2),
        "satisfaction": 100 * _clip01((r["job_satisfaction_score"] - 4) / 5),
    }

RADAR_LABELS = {
    "English": dict(sleep="Sleep", calm="Calm", energy="Low burnout", focus="Focus", recovery="Recovery", satisfaction="Satisfaction"),
    "العربية": dict(sleep="النوم", calm="الهدوء", energy="قلة الإرهاق", focus="التركيز", recovery="التعافي", satisfaction="الرضا"),
}


def _row_df(r: dict) -> pd.DataFrame:
    return pd.DataFrame([r])


def predict_one(model, r: dict) -> float:
    return float(np.clip(model.predict(_row_df(r))[0], 3, 10))


def build_report(model, row: dict, df: pd.DataFrame, target: str, lang: str = "English", top_k: int = 5) -> dict:
    ar = lang == "العربية"
    L = "ar" if ar else "en"
    lever_defs = [l for l in _levers() if l["when"](row)]

    variants = [row] + [{**row, **l["change"](row)} for l in lever_defs]
    preds = np.clip(model.predict(pd.DataFrame(variants)), 3, 10)
    base = float(preds[0])

    recs = []
    for l, p in zip(lever_defs, preds[1:]):
        gain = float(p - base)
        title, body = l[L][0], l[L][1](row)
        recs.append(dict(key=l["key"], icon=l["icon"], title=title, body=body, gain=gain, new_score=float(p)))
    recs.sort(key=lambda x: -x["gain"])
    helpful = [r for r in recs if r["gain"] >= 0.01]

    # joint plan = apply every helpful change together
    combined = dict(row)
    for l in lever_defs:
        if any(h["key"] == l["key"] for h in helpful):
            combined.update(l["change"](row))
    plan_score = predict_one(model, combined) if helpful else base

    # peers
    y = df[target].dropna()
    pct = float((y < base).mean() * 100)
    job_mean = float(df.loc[df["job_type"] == row["job_type"], target].mean()) if "job_type" in df else float("nan")
    overall = float(y.mean())

    # strengths / risks
    avg_row = {c: float(df[c].mean()) for c in row if c in df and pd.api.types.is_numeric_dtype(df[c])}
    avg_row.update({k: row[k] for k in row if k not in avg_row})
    mine, avg = composites(row), composites(avg_row)
    diffs = {k: mine[k] - avg[k] for k in mine}
    lab = RADAR_LABELS[lang]
    strengths = [(lab[k], d) for k, d in sorted(diffs.items(), key=lambda kv: -kv[1]) if d > 4][:3]
    risks = [(lab[k], d) for k, d in sorted(diffs.items(), key=lambda kv: kv[1]) if d < -4][:3]

    band = ("high" if base >= 7.5 else "mid" if base >= 5.5 else "low")
    headline = {
        "en": dict(high="Strong expected productivity", mid="Moderate expected productivity", low="Expected productivity is under pressure"),
        "ar": dict(high="إنتاجيتك المتوقعة قوية", mid="إنتاجيتك المتوقعة متوسطة", low="إنتاجيتك المتوقعة تحت ضغط"),
    }[L][band]
    summary = (
        f"أعلى من {pct:.0f}% من المشاركين، ومتوسط وظيفتك {job_mean:.2f} ومتوسط الكل {overall:.2f}." if ar else
        f"Higher than {pct:.0f}% of respondents · your job-type average is {job_mean:.2f} · overall average {overall:.2f}."
    )
    return dict(score=base, percentile=pct, job_mean=job_mean, overall=overall, band=band,
                headline=headline, summary=summary, recs=helpful[:top_k], all_recs=recs,
                plan_score=plan_score, plan_gain=plan_score - base,
                strengths=strengths, risks=risks, radar_you=mine, radar_avg=avg, radar_labels=lab)


def report_as_text(row: dict, rep: dict) -> str:
    """Compact English context for the chatbot."""
    recs = "; ".join(f"{r['title']} (+{r['gain']:.2f})" for r in rep["recs"]) or "none needed"
    return (f"Latest prediction: {rep['score']:.2f}/10 (percentile {rep['percentile']:.0f}, job avg {rep['job_mean']:.2f}, overall avg {rep['overall']:.2f}).\n"
            f"Inputs: {row}\nTop what-if recommendations: {recs}\n"
            f"Combined plan would reach about {rep['plan_score']:.2f}.")
