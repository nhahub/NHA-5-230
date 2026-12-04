# MONTIG | منتج — Productivity Intelligence

## التشغيل
```bash
pip install -r requirements.txt
# 1) حط الداتا: data/productivity_dataset.csv  (أو ارفعها من جوه التطبيق)
# 2) (اختياري لكن مهم) درّب الموديلات بدون perceived_productivity_score
python -m src.train            # كامل  |  --quick للتجربة
# 3) شغّل
streamlit run app/app.py
```
- لو `models/best_model.joblib` مش موجود، التطبيق بيدرّب موديل سريع تلقائيًا (HistGradientBoosting) عشان يشتغل فورًا.
- لو الموديل القديم (اللي فيه perceived) موجود، التطبيق بيتجاهله ويدرّب موديل جديد.
- Gemini: اكتب المفتاح في صفحة **AI Coach** أو في `.streamlit/secrets.toml` (`GEMINI_API_KEY`).
- زرار الترجمة (تحت يمين/شمال) بيحوّل الواجهة والنصايح EN ⇄ AR مع RTL كامل.
- الألوان: عدّل `AC, AC2` أول `app/app.py` (مثلاً `#22d3ee` / `#8b5cf6` لألوان NABD).

## الملفات
`src/preprocess.py` تنضيف + features · `src/train.py` تدريب/ضبط · `src/insights.py` رؤى وتوصيات · `src/gemini.py` كلاينت Gemini · `app/app.py` الداشبورد
