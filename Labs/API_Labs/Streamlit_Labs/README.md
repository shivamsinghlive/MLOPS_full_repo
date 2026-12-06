# Streamlit Lab: Wine Cultivar Classifier (Streamlit + FastAPI)

The original lab built a one-page Streamlit dashboard for the Iris model from the FastAPI lab. This submission rebuilds it as a self-contained, multi-page ML app:

- a new dataset and its own training pipeline with model selection,
- a stricter FastAPI backend with richer endpoints,
- four Streamlit pages: single prediction, batch scoring, data exploration and a live model card,
- automated tests and reproducible screenshots.

The original walkthrough is kept in [ORIGINAL_LAB_README.md](ORIGINAL_LAB_README.md).

![Predict page](assets/results/01_predict_sliders.png)

## What changed

| Area | Original lab | This version |
|---|---|---|
| **Dataset** | Iris (4 features) | UCI Wine: 178 wines, 13 chemical measurements, 3 cultivars (grape varieties) |
| **Training** | One decision tree, no evaluation, in a different lab folder | [`backend/train.py`](backend/train.py) compares 4 pipelines with 5-fold stratified CV, refits the best on the training split, evaluates on a held-out split and saves the model with a metadata "model card" |
| **API** | `GET /` and `POST /predict` (class id only). The model is reloaded from disk on every request. | [`backend/main.py`](backend/main.py): `GET /`, `GET /model/info`, `POST /predict` (class, calibrated probabilities, out-of-range warnings) and `POST /predict/batch`. The model loads once at startup. Strict validation returns 422 for missing, negative or misspelled fields. A latency header is added to every response. |
| **UI structure** | Single page | Four pages via `st.navigation` / `st.Page`, with a shared sidebar showing backend health and latency |
| **Predict page** | Sliders or JSON upload, result shown as text | Presets (dataset average, typical cultivar, random dataset wine with its true label), sliders grouped in an `st.form`, the original JSON upload, probability chart, "your wine vs. cultivar averages" chart, out-of-range warning, prediction history with CSV export |
| **Batch Prediction** | None | CSV/JSON upload with validation, scored in one API call. If labels are present: accuracy, confusion matrix and misclassified rows. Results download as CSV. |
| **Data Explorer** | None | Scatter plot of any two features (click the legend to highlight a cultivar; your last wine is overlaid), box plots, correlation heatmap, raw data |
| **Model Insights** | None | Model card read live from `/model/info`: CV leaderboard, test metrics, confusion matrix, permutation importance, per-class metrics, hyperparameters |
| **Robustness** | A non-200 health check showed a warning *and* a success box. The UI checked for the model file on the backend's disk. Hard-coded backend URL. | Readable errors and toasts when the backend is down, model status read from the API, cached health check with latency and a re-check button, backend URL configurable with `BACKEND_URL` |
| **Quality** | No tests, `requirements.txt` encoded as UTF-16 | 18 pytest tests (API + Streamlit `AppTest`), a Playwright end-to-end script that also regenerates the screenshots, pinned UTF-8 requirements |

## Architecture

```mermaid
flowchart LR
    T["backend/train.py<br/>5-fold CV over 4 pipelines"] --> M[("model/wine_model.joblib<br/>pipeline + model card")]
    T --> S["data/wine_batch_sample.csv<br/>(held-out test split)"]
    M -->|loaded once at startup| A["FastAPI backend<br/>backend/main.py :8000"]
    D["Streamlit frontend<br/>src/Dashboard.py :8501"] -->|"GET / (health)"| A
    D -->|"POST /predict"| A
    D -->|"POST /predict/batch"| A
    D -->|"GET /model/info"| A
```

```
Streamlit_Labs/
├── backend/
│   ├── train.py                  # model selection, evaluation, packaging
│   ├── main.py                   # FastAPI service
│   └── model/wine_model.joblib   # fitted pipeline + metadata (committed, ready to serve)
├── src/
│   ├── Dashboard.py              # entry point: page config, navigation, backend-status sidebar
│   ├── common.py                 # API client, dataset loader, shared chart colours/helpers
│   └── views/                    # predict.py, batch.py, explorer.py, insights.py
├── data/
│   ├── test.json                 # single wine, original lab format {"input_test": {...}}
│   ├── test_out_of_range.json    # wine with impossible values: shows the range guard
│   └── wine_batch_sample.csv     # 45 labelled test-split wines for the Batch page
├── tests/                        # test_api.py (FastAPI), test_app.py (Streamlit AppTest)
├── scripts/capture_screenshots.py
├── assets/results/               # screenshots used below
├── .streamlit/config.toml        # theme colour, minimal toolbar, no usage stats
├── requirements.txt / requirements-dev.txt
└── ORIGINAL_LAB_README.md
```

## How to run

Tested with Python 3.11 on macOS. The pinned pandas and NumPy versions need Python 3.11 or newer.

```bash
cd Labs/API_Labs/Streamlit_Labs
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) (optional) retrain - a trained model is already committed
(cd backend && python train.py)

# 2) terminal 1, from Streamlit_Labs/ - start the API (Swagger docs at http://localhost:8000/docs)
cd backend && uvicorn main:app --reload

# 3) terminal 2, from Streamlit_Labs/ with the venv activated - start the dashboard (http://localhost:8501)
streamlit run src/Dashboard.py
```

To use an API that is not on `localhost:8000`, set it before step 3:

```bash
BACKEND_URL=http://host:port streamlit run src/Dashboard.py
```

### Tests

```bash
pip install -r requirements-dev.txt
pytest -q                     # 18 passed
```

- [`tests/test_api.py`](tests/test_api.py) checks the following against the real model:
  - health, prediction, probabilities that sum to 1, and the out-of-range warning;
  - 422 responses for missing, negative, misspelled and non-numeric inputs;
  - batch-vs-single consistency, and at least 95% accuracy on the labelled sample;
  - completeness of the model card.
- [`tests/test_app.py`](tests/test_app.py) runs the Streamlit app headless with `AppTest`, with the backend deliberately unreachable. It checks that:
  - every page renders without an exception;
  - preset buttons fill the sliders;
  - pressing Predict shows an error instead of crashing.

### Reproducing the screenshots

With both servers running:

```bash
python scripts/capture_screenshots.py
```

This drives the app in headless Chrome through the flow shown below. It fails if any page shows a Python exception, so it also works as an end-to-end test.

## Results

### Model selection (`python backend/train.py`)

The data was split 133 train / 45 test, stratified, with `random_state=42`.

| Candidate pipeline | 5-fold CV accuracy (train split) |
|---|---|
| **SVM, RBF kernel (StandardScaler + Platt-calibrated SVC)**: selected | **99.26% ± 1.48%** |
| Random Forest (300 trees) | 98.52% ± 2.96% |
| Logistic Regression (StandardScaler) | 97.75% ± 1.84% |
| k-Nearest Neighbors, k=7 (StandardScaler) | 96.27% ± 2.34% |

Held-out test split: **accuracy 97.8% (44/45)**, macro-F1 0.976, log-loss 0.080. The only error is one Cultivar 3 wine predicted as Cultivar 2. The most important features are flavanoids, proline and OD280/OD315.

### Screenshots

**1. Predict: presets and sliders.** The page above shows the typical Cultivar 3 wine predicted with 98.9% confidence.
- The dot plot places the wine's 13 measurements (◆) next to each cultivar's average, in standard deviations from the dataset mean. Features are sorted from most to least class-separating.
- The history table keeps every prediction of the session and exports it as CSV.

**2. Predict: original JSON upload, with an out-of-range input.** [`data/test_out_of_range.json`](data/test_out_of_range.json) has malic acid, color intensity and proline values far outside anything seen in training.

The model still answers "Cultivar 2" with **91.8% confidence**. Calibrated probabilities do not protect against inputs unlike the training data. That is why the API returns explicit range warnings, which the UI shows as a caution banner. The ◆ markers are clamped at +4σ.

![Out-of-range prediction](assets/results/04_predict_json_out_of_range.png)

**3. Batch Prediction** on [`data/wine_batch_sample.csv`](data/wine_batch_sample.csv), the 45 labelled test wines, scored in one `POST /predict/batch` call:
- 97.8% accuracy, matching the training report.
- Confusion matrix and the misclassified row.
- 7 rows flagged as out of range. All 7 are still predicted correctly, while the one real mistake is in range at 85.8% confidence. The warning is a signal to review the row, not an error detector.

![Batch prediction](assets/results/05_batch_prediction.png)

**4. Data Explorer.** On the scatter plot, flavanoids vs. proline almost separates the three cultivars on its own. The ◆ is the last wine sent to the model. The correlation heatmap uses a diverging blue–grey–red scale, next to a table of the strongest pairs.

![Explorer scatter](assets/results/02_data_explorer_scatter.png)
![Explorer correlations](assets/results/03_data_explorer_correlations.png)

**5. Model Insights**, a live model card from `GET /model/info`. It shows:
- the CV leaderboard (mean ± std, selected model highlighted);
- the test confusion matrix;
- permutation importance (increase in test log-loss over 30 shuffles, ± std);
- per-class metrics and hyperparameters.

Retraining updates this page with no UI change.

![Model insights](assets/results/06_model_insights.png)

**6. FastAPI docs.** The auto-generated Swagger UI lists the four endpoints and the validated schemas.

![FastAPI docs](assets/results/07_fastapi_docs.png)

**7. Backend offline.** The sidebar shows the status and the command to start the API. Predicting shows a toast and an inline error instead of a stack trace.

![Backend offline](assets/results/08_backend_offline.png)

## API reference

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Health check: `status`, `model_loaded`, `model_name`, `model_version` |
| `GET` | `/model/info` | Model card: leaderboard, test metrics, confusion matrix, per-class metrics, permutation importance, training feature ranges, hyperparameters |
| `POST` | `/predict` | One wine, 13 numeric fields, all ≥ 0, unknown fields rejected |
| `POST` | `/predict/batch` | `{"instances": [...]}` with 1–5000 wines |

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "alcohol": 14.06, "malic_acid": 2.15, "ash": 2.61, "alcalinity_of_ash": 17.6,
  "magnesium": 121, "total_phenols": 2.6, "flavanoids": 2.51, "nonflavanoid_phenols": 0.31,
  "proanthocyanins": 1.25, "color_intensity": 5.05, "hue": 1.06,
  "od280_od315_of_diluted_wines": 3.58, "proline": 1295}'
```

```json
{"class_id": 0, "class_name": "Cultivar 1", "confidence": 0.9875,
 "probabilities": {"Cultivar 1": 0.9875, "Cultivar 2": 0.0112, "Cultivar 3": 0.0013},
 "warnings": []}
```

## Streamlit features used

| Feature | Where |
|---|---|
| `st.navigation` and `st.Page` (instead of the `pages/` folder convention) | `Dashboard.py` routes the pages in `views/`; shared sidebar in one place |
| `st.form` and `st.form_submit_button` | 13 sliders change without rerunning the app until **Predict** is pressed |
| Widget `on_click` callbacks writing to `st.session_state` | Preset buttons set slider values. Values, last result and history survive page switches. |
| `st.cache_data` with `ttl` | Dataset loading, backend health (5 s) and model card (60 s) |
| `st.file_uploader`, `st.json`, `st.download_button` | JSON/CSV upload with preview; CSV export of history and predictions |
| `st.segmented_control`, `st.tabs`, `st.columns`, `st.expander` | Layout |
| `st.metric(border=True)`, `st.column_config.ProgressColumn` | KPI tiles; confidence bars inside tables |
| `st.altair_chart` | Charts with tooltips, legend-click highlighting and fixed cultivar colours; the three colours were checked for colour-blind separation |
| `st.spinner`, `st.toast`, `st.success` / `st.warning` / `st.error` / `st.info` | Feedback and status |
| `st.context.theme` | Charts switch to dark-mode colours if the viewer picks the dark theme |
| `streamlit.testing.v1.AppTest` | Headless UI tests |

## Limitations

- The dataset is small: 178 wines, 45 in the test split. A single wine changes test accuracy by about 2.2 points, so the CV mean ± std is the more reliable estimate.
- The range guard checks each feature against its training-split min/max. It does not catch unusual *combinations* of in-range values, and it is not a full data-drift monitor.
- The "Random wine" preset samples the whole dataset, which includes training rows. Its ✅/❌ check is a demo, not an accuracy measure. Use the Batch page with the test split for that.
