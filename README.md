# EduPro: Predictive Modelling for Course Demand & Revenue Forecasting

Uses **only** `data/EduPro_Online_Platform.xlsx` (Users, Teachers, Courses, Transactions). No external or synthetic data.

## Environment
- Python **3.12** (tested 3.12.3; pandas 3 requires Python >= 3.11)
- Exact library versions are pinned in `requirements.txt`; `train.py` also records the versions it ran with in
  `artifacts/results.json -> environment`.
- The dashboard **fits the small pre-launch model at start-up** instead of loading a pickled model, so it cannot be
  affected by scikit-learn version differences.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train.py                  # ~1-2 min: backtests, statistics, forecasts -> artifacts/
python tests/test_pipeline.py    # leakage, identity and feature-set tests
python tests/test_dashboard.py   # every dashboard page in real Streamlit
streamlit run app.py
```

## Layout
| Path | Purpose |
|---|---|
| `edupro/data.py` | load, validate, merge Courses <-> Transactions <-> Teachers |
| `edupro/features.py` | price/duration/rating/experience buckets, level encoding, expertise-match score, leakage-free historical features, pre-launch feature set, correlation filter |
| `edupro/modeling.py` | Linear/Ridge/Lasso/RF/GBM, baselines, empirical-Bayes shrinkage, walk-forward validation, bootstrap tests, heterogeneity bound |
| `edupro/simulate.py` | scenario simulator (pre-launch attributes only) |
| `train.py` | full pipeline; writes CSV/JSON/PNG artifacts |
| `app.py`, `.streamlit/config.toml` | Streamlit dashboard (7 modules) and theme |
| `reports/` | research paper and executive summary (.docx and .pdf) |

## Method summary
- **Panel for existing courses.** Transactions are aggregated to a course x month panel. A row for month *m* uses only
  transactions from months before *m*, and the first three months (Jan-Mar) are used only to build history. The modelling
  panel therefore covers **April-December: 60 courses x 9 months = 540 rows**.
- **Validation.** Walk-forward: for each of Oct, Nov, Dec the models train only on earlier months (train Apr-Sep for October,
  and so on). The test set is 3 months x 60 courses = 180 course-months.
- **No year-end rating in the monthly models.** The workbook has one rating snapshot per course, so using it to predict earlier months would
  leak later information. The primary models, revenue models and permutation importance exclude rating features (39 features); a
  labelled sensitivity run adds them (44) and gives the same conclusion.
- **Baselines.** Every ML model is compared with naive benchmarks and an empirical-Bayes shrinkage forecaster using a paired
  bootstrap over courses.
- **Revenue.** Modelled directly and as price x predicted enrollments (revenue equals price exactly for every paid
  transaction). Category revenue is the sum of course forecasts.
- **New (cold-start) courses.** Only features known **before launch** are used: price, duration, level, category. Course rating
  (accrues after launch) and instructor aggregates (computed from a course's own transactions) are excluded, and shown only in
  clearly labelled sensitivity variants. Evaluated by repeated 5-fold CV across the 60 courses against a mean baseline.
  If the model does not beat the baseline, the simulator runs in an explicit "no-skill" mode.

## Headline findings (and their limits)
- No evidence that course demand differs beyond random variation (chi-square p = 0.60). That is absence of evidence, not proof
  of identical demand; a heterogeneity bound in the paper quantifies what differences the data could still hide.
- No ML model significantly beat a platform-average baseline for enrollments in the 3-month backtest.
- Revenue forecasts are accurate mostly because price is known; accuracy is measured on only 3 held-out months of one year
  and should not be read as proof of reliable long-term forecasting.
