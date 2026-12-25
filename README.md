# 🏥 Health Tracker Dashboard

> Automated health data visualization from Garmin, DEXA scans, blood tests, and cognitive assessments.  
> Charts auto-regenerate via GitHub Actions on data push.  
> **[→ Interactive Dashboard (GitHub Pages)](https://ksk5429.github.io/health_tracker/)**

---

## 📍 Status

| | |
|---|---|
| Stage | Paused. The data ends in April 2026 (see [Data Sources](#-data-sources)) and nothing has been added since |
| Works today | Derived metrics, charts and the interactive pages build from the committed files (25 Dec 2026, Python 3.12, pandas 3.1, plotly 7.3) |
| Corrected on 25 Dec 2026 | Until then the creatinine charts also showed the BUN/creatinine ratio (13) as a creatinine value, and AST and ALT were missing on the interactive page and in the projections. Some limits had wrong names: total cholesterol of 240 is "high", not "borderline", and HDL below 40 is the risk, not a "low risk". The limit for creatinine was 1.2 in one chart and 1.3 in another, and 1.28 was printed as 1.3. The blood values in `data/` were right |
| Not yet | The "Stress vs Recovery" charts are empty, because `etl.py` found no stress values in the Garmin files |
| Not run | `etl.py`, because the raw Garmin files are not in the repository |
| Last checked | 25 Dec 2026, by an AI agent (scripts, `tests/`, a look at every chart); no person has checked this |

---

## 📊 Key Metrics

![KPI Cards](dashboard/charts/00_kpi_cards.png)

---

## 🦴 Body Composition (DEXA)

4 whole-body DXA scans tracking bone density, lean mass, fat distribution, and visceral adipose tissue.

![Body Composition](dashboard/charts/01_body_composition.png)

<details>
<summary>🔬 DEXA Radar — Normalized Body Composition Profile</summary>

![DEXA Radar](dashboard/charts/08_dexa_radar.png)

</details>

---

## 🏃 Daily Activity (Garmin)

278 days of continuous tracking: steps, distance, calories, heart rate, floors climbed, and intensity minutes.

![Activity Overview](dashboard/charts/02_activity_overview.png)

### 📅 Health Calendar Heatmaps

6 metrics as GitHub-style contribution calendars — aligned to visually correlate patterns across days.

![Health Heatmaps](dashboard/charts/06_health_heatmaps.png)

---

## 😴 Sleep Architecture

Nightly sleep stages (deep, light, REM), sleep scoring, HRV trends, and body battery recovery balance.

![Sleep Architecture](dashboard/charts/03_sleep_architecture.png)

---

## 🩸 Blood Biomarkers

4 comprehensive blood panels (Jun 2023 → Apr 2026): lipid profile, metabolic markers, liver/kidney function, thyroid.

The limits for cholesterol are those of [ATP III](https://www.nhlbi.nih.gov/files/docs/guidelines/atglance.pdf) (NIH, 2001), and the one for creatinine is the upper end for men at [MedlinePlus](https://medlineplus.gov/ency/article/003475.htm). Limits differ between laboratories.

![Blood Biomarkers](dashboard/charts/04_blood_biomarkers.png)

---

## 💪 Workout Analysis

468 tracked workouts: type distribution, weekly frequency, duration patterns, HR zones, VO2max progression.

![Workout Analysis](dashboard/charts/05_workout_analysis.png)

---

## 🔗 Cross-Domain Correlations

How sleep, stress, HRV, and activity interact across the full dataset.

![Correlations](dashboard/charts/07_correlations.png)

---

## 🧠 Tier 1: Derived Intelligence

Computed from raw data — no new sensors needed. Answers: "Should I train today?" and "Is this biomarker trending toward trouble?"

### Recovery Score (0-100)

Composite of HRV (40%), Sleep Score (35%), inverse Resting HR (25%). Personal z-score baselines, not population norms.

![Recovery Score](dashboard/charts/09_recovery_score.png)

### Training Load & Acute:Chronic Workload Ratio

TRIMP-based load tracking with Gabbett (2016) injury risk zones. Sweet spot = 0.8-1.3 ACR.

![Training Load](dashboard/charts/10_training_load.png)

### Lag-Correlation Matrix

Does yesterday's X predict today's Y? Strongest finding: HRV → next-day Resting HR (r=-0.45).

![Lag Correlations](dashboard/charts/11_lag_correlations.png)

### Blood Biomarker Trajectories (12-month projection)

A straight line through the measured values with its 95 % prediction interval. It rests on 3 or 4 values, so the intervals are wide: read it as a question for the next blood test, not as a forecast. `data/processed/derived_blood_alerts.csv` names the markers whose line lies beyond a limit.

![Blood Trajectories](dashboard/charts/12_blood_trajectories.png)

### Body Recomposition (DEXA)

Fat vs lean mass changes, partitioning ratio (P-ratio), and monthly rates across DEXA scan periods.

![Recomposition](dashboard/charts/13_recomposition.png)

---

## 📁 Data Sources

| Source | Records | Date Range | Format |
|--------|---------|------------|--------|
| Garmin Daily | 278 days | Jun 2025 – Mar 2026 | JSON |
| Garmin Activities | 468 workouts | Jun 2025 – Mar 2026 | CSV |
| DEXA Scans | 4 scans | May 2025 – Apr 2026 | Excel |
| Blood Tests | ~150 markers | Jun 2023 – Apr 2026 | Excel |
| Grip Strength | 1 measurement | Apr 2026 | CSV |
| N-back Cognitive | 5 sessions | Mar 2026 | CSV |

## 🛠️ How It Works

```
data/          ← Raw data (Garmin JSON, Excel, CSV)
scripts/
  etl.py               ← Parse all sources → data/processed/*.csv
  derived_metrics.py    ← Tier 1 intelligence (recovery, ACR, z-scores, projections)
  generate_charts.py    ← Matplotlib charts → dashboard/charts/
  generate_interactive.py ← Plotly HTML → dashboard/interactive/
dashboard/
  charts/      ← SVG + PNG for README
  interactive/ ← Plotly HTML for GitHub Pages
```

### Regenerate Charts

```bash
pip install -r requirements.txt
python scripts/etl.py
python scripts/derived_metrics.py
python scripts/generate_charts.py
python scripts/generate_interactive.py
```

Leave out `etl.py` unless the raw Garmin files are in `data/garmin/`: without them it stops with an error.

### Add New Data

1. Drop new Garmin JSONs into `data/garmin/`
2. Update Excel files in `data/dexa/` or `data/blood_tests/`
3. Run the pipeline or push to trigger GitHub Actions

---

## 📜 License

Personal health data — not for redistribution. Code is MIT.
