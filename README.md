# Predictive Maintenance Classification

![Python](https://img.shields.io/badge/python-3.11-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.0-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.58.0-blueviolet.svg)
![Pandas](https://img.shields.io/badge/Pandas-3.0.3-brightgreen.svg)
![Plotly](https://img.shields.io/badge/Plotly-6.8.0-3f4f75.svg)

An interactive **Streamlit dashboard** that simulates a milling machine's sensor feed and uses a trained **Random Forest classifier** to predict, in real time, whether the machine is operating normally or heading toward one of five failure modes.

The model is trained on the [AI4I 2020 Predictive Maintenance dataset](https://www.kaggle.com/datasets/shivamb/machine-predictive-maintenance-classification) — 10,000 rows of synthetic but realistic sensor readings from an industrial milling process.

## What the app does

1. You move sliders for five live sensor readings (air temperature, process temperature, rotational speed, torque, tool wear) plus the product quality type (Low/Medium/High).
2. Those six values are fed straight into the pre-trained model (`model.joblib`) and a prediction updates instantly — no button required.
3. The dashboard shows:
   - **Live Simulation** — gauges for each sensor reading, a machine health status card (✅ normal / 🚨 failure), and a per-class confidence breakdown.
   - **Model Insights** — feature importances, a full classification report, and a confusion matrix, all computed live from the held-out test split (not hardcoded).
   - **About** — a summary of the model, inputs/outputs, and a known limitation (see below).
4. A sidebar has one-click **scenario presets** (Normal, Heat Dissipation Failure, Power Failure, Overstrain Failure) loaded from real rows the model is confirmed to classify correctly.

## Machine learning concepts used

- **Supervised multi-class classification** — predicting one of six failure-type labels from sensor features.
- **Model comparison** — the training notebook benchmarks four algorithms (Logistic Regression, Decision Tree, Random Forest, SVM) on the same train/test split before selecting the best performer.
- **Random Forest Classifier** — an ensemble of decision trees (bagging) used as the final model for its robustness to noisy/imbalanced tabular data and built-in feature importance scoring.
- **Categorical encoding** — `OrdinalEncoder` maps product quality (`L`/`M`/`H`) to ordered integers; `LabelEncoder` maps the six failure-type strings to class indices.
- **Train/test split** — an 80/20 split (`random_state=42`) used consistently for both training and the live metrics shown in the app, to avoid data leakage.
- **Evaluation metrics** — accuracy, precision, recall, F1-score (`classification_report`) and a confusion matrix, computed per class.
- **Feature importance** — Random Forest's `feature_importances_` is surfaced in the dashboard to show which sensor readings drive predictions most.
- **Class imbalance** — the dataset has only ~3.4% failure rows, and two of the six failure classes are rare enough that the model never predicts them; this is documented in the app rather than hidden.
- **Model persistence** — the trained estimator is serialized with `joblib` and loaded by the app at runtime, decoupling training from inference.

## Dataset

| Feature | Description |
|---|---|
| `Type` | Product quality variant: Low, Medium, or High |
| `Air temperature [K]` | Random-walk process, ~300 K |
| `Process temperature [K]` | Random-walk process, air temperature + 10 K |
| `Rotational speed [rpm]` | Derived from ~2860 W power with added noise |
| `Torque [Nm]` | Normally distributed around 40 Nm |
| `Tool wear [min]` | Accumulates faster for higher-quality variants |
| `Target` / `Failure Type` | Binary failure flag and the specific failure mode (label) |

Failure modes: `No Failure`, `Heat Dissipation Failure`, `Power Failure`, `Overstrain Failure`, `Tool Wear Failure`, `Random Failures`.

> **Known limitation:** `Tool Wear Failure` and `Random Failures` have so few examples in the training data that the model never predicts them in practice. The app surfaces this explicitly instead of hiding it.

## Project structure

```
.
├── app.py                                          # Streamlit dashboard (inference + visualization)
├── Machine_Predictive_Maintenance_Classification.ipynb  # Training notebook: EDA, encoding, model comparison, export
├── model.joblib                                    # Trained Random Forest classifier
├── predictive_maintenance.csv                      # AI4I dataset (10,000 rows)
├── requirements.txt                                # Pinned dependencies
├── setup.bat                                        # One-time virtual env + dependency setup (Windows)
├── run.bat                                          # Launches the app using the project venv (Windows)
└── .streamlit/config.toml                          # Streamlit theme/config
```

## Running locally

**Windows (quickest path):**
```bash
setup.bat   # creates .venv and installs dependencies, run once
run.bat     # launches the app
```

**Manual / cross-platform:**
```bash
python -m venv .venv
.venv\Scripts\activate     # source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Retraining the model

Open `Machine_Predictive_Maintenance_Classification.ipynb` (works in Jupyter or Google Colab) to see the full pipeline: loading the CSV, encoding categorical features, splitting train/test, training and comparing four classifiers, and exporting the chosen Random Forest with `joblib.dump`.

## Disclaimer

This project uses a synthetic dataset for educational and demonstration purposes. Predictions do not represent real-world maintenance guarantees.
