# MONTIG | مُنتِج

### Social Media Impact Analysis & Digital Wellbeing

MONTIG is a DEPI final project for the **Data Analytics / Junior Data Analyst** track (NHA-5-230). It explores how social media habits relate to productivity, sleep, stress, burnout, and job satisfaction across a survey of **30,000 respondents and 19 columns**.

The project brings together five Power BI dashboards, 29 SQL business questions, a Python machine-learning workflow, and a bilingual Streamlit app with an optional Gemini-powered coach.

**Power BI report:** [Open the interactive dashboards](https://app.powerbi.com/view?r=eyJrIjoiODk5Y2ExMzItZDQzMi00NmI4LWJhYTctNDNmNGE5ODZiYzc2IiwidCI6ImVhZjYyNGM4LWEwYzQtNDE5NS04N2QyLTQ0M2U1ZDc1MTZjZCIsImMiOjh9)

**Streamlit app:** [Open MONTIG](https://myappuctiveapp.streamlit.app/)

> The analysis describes patterns and relationships in survey data. It does not establish that social media use causes changes in productivity, sleep, or stress.

## Project files

```text
.
├── Dashboards/
│   ├── Social Media Impact Analysis & Digital Wellbeing Ecosystem.pbix
│   └── Social Media Impact Analysis.pbix
├── Dataset/
│   └── productivity_dataset.csv
├── ML Model and Steamlit/
│   ├── app/app.py
│   ├── data/                 # productivity.csv and cleaned.csv
│   ├── models/               # trained model and evaluation outputs
│   ├── notebooks/            # cleaning, EDA, and modeling
│   ├── src/                  # preprocessing, training, insights, Gemini client
│   └── requirements.txt
├── SQL/
│   ├── montig_29_queries.sql
│   └── SQL .pdf
├── Final Presentation.pdf
├── Infographic.pdf
├── Proposal.pdf
└── README.md
```

## The five Power BI dashboards

| # | Dashboard | Main question |
|---|---|---|
| 01 | Social Media Usage Overview | Which platforms are most popular, and which groups receive the most notifications? |
| 02 | Productivity & Work Performance | How do work hours, social media use, and coffee consumption vary with productivity? |
| 03 | Wellbeing, Sleep & Burnout | How do sleep, stress, burnout, and job satisfaction differ across groups? |
| 04 | Digital Habits & Focus | How common are focus apps and digital wellbeing tools, and how do habits differ? |
| 05 | Workforce Segmentation & Insights | How do productivity and wellbeing indicators vary by age, job type, and gender? |

The report also includes a Home page for navigation between dashboards.

## Run the Streamlit app locally

The repository includes `ML Model and Steamlit/data/cleaned.csv` and a saved model, so the app can run without training a model first.
Use **Python 3.10 or newer**.

```bash
cd "ML Model and Steamlit"
python -m venv .venv
```

Activate the environment and install the dependencies:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

```bash
# macOS / Linux
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Start the app from the `ML Model and Steamlit` folder:

```bash
streamlit run app/app.py
```

The app opens in a browser at `http://localhost:8501`. Its pages are **Overview, Analysis, Insights, Segments, Models, Predict, Recommendations,** and **AI Coach**. You can switch between English and Arabic in the app.

### Optional Gemini coach

The AI Coach needs a Gemini API key. Set `GEMINI_API_KEY` as an environment variable, or add it to `ML Model and Steamlit/.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "your-key"
```

Keep the key private and do not commit `secrets.toml`.

## Retrain the productivity model

Run these commands from the `ML Model and Steamlit` folder:

```bash
python -m src.train
```

For a smaller, faster run, use:

```bash
python -m src.train --quick
```

The training script reads `data/productivity_dataset.csv` if it exists; otherwise it uses `data/cleaned.csv`. To train from the raw dataset in the repository, copy `Dataset/productivity_dataset.csv` into `ML Model and Steamlit/data/productivity_dataset.csv` first.

Training compares regression models with cross-validation, selects the best by cross-validated R², and evaluates it on a held-out test split. It writes the model and evaluation files to `models/`, including `best_model.joblib`, `meta.json`, `model_comparison.csv`, `feature_importance.csv`, and `test_predictions.csv`.

The prediction target is `actual_productivity_score`. The model excludes `perceived_productivity_score` because that field is a self-rating of the same outcome and would leak the answer into the inputs. Preprocessing and feature engineering are part of the saved pipeline.

## Notebooks

Open the notebooks in `ML Model and Steamlit/notebooks/` in this order:

1. `01_cleaning_inspection.ipynb` — inspect and prepare the dataset.
2. `02_eda.ipynb` — explore patterns in work, digital habits, wellbeing, and productivity.
3. `03_modeling.ipynb` — train and compare productivity models.

## SQL analysis

`SQL/montig_29_queries.sql` contains 29 SQL Server questions. The comments above each query describe the question and suggested way to present the result.

To run them, create a SQL Server database, import `Dataset/productivity_dataset.csv` into a table named `social_media_vs_productivity`, then open the SQL file in SSMS or Azure Data Studio. The queries use the CSV's underscore-style column names, such as `job_type` and `daily_social_media_time`.

For results that match the Power BI report, use the cleaned 29,863-row table produced by the Power Query steps instead of the raw 30,000-row CSV. Column types can be set during import; the queries cast numeric fields before calculating averages.

## Open the Power BI report

1. Open `Dashboards/Social Media Impact Analysis & Digital Wellbeing Ecosystem.pbix` in Power BI Desktop.
2. If Power BI asks for the data source, open **Home → Transform data**, select the `Productivity` query, and update its source to `Dataset/productivity_dataset.csv`.
3. Select **Close & Apply**, then use the Home page to move between dashboards. In Power BI Desktop, Ctrl+click a navigation button.

## Team

| Member | Contribution |
|---|---|
| Ahmed Fathallah | Data collection, cleaning, project idea, ML model, Streamlit app, maintenance |
| Mohamed Mohamed | Business domain, database schemas, SQL queries, Dashboard 01 |
| Samaa Elsayed | Data cleaning pipelines, Dashboard 02 |
| Sama Hatem | DAX measures, statistical analysis, Dashboard 03 |
| Habiba Alaa | Power Query ETL, data model optimisation, Dashboard 04 |
| Farah Ahmed | Requirements, business questions, documentation, presentations, Dashboard 05 |

## Tech stack

Power BI Desktop and Service, DAX, Power Query, SQL Server, Python, pandas, NumPy, scikit-learn, XGBoost, LightGBM, Plotly, Streamlit, and Gemini API.
