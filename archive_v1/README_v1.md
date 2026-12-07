# EnergyTwin Smart – code, results and prototype (companion archive)

Companion material of the article *Beyond Point Accuracy: Tree Ensembles, LSTM, and Peak-Alert Policies for Residential
Load Forecasting* (M. Agdouz, H. Nazih, Z. Bennaqt, EMSI, 2026).

## Contents
| Path | What |
|---|---|
| `EnergyTwin_Etape1_model_comparison.ipynb` | main comparison (6 core models, two datasets, 16 configurations per model) |
| `EnergyTwin_Etape1_complements.ipynb` | statistical tests, ablations, alerts, intervals, robustness, serving (reads `results/complements`) |
| `energytwin_core.py` | data loading (causal imputation), windows, models, metrics, tests |
| `experiments/exp1 … exp16` | one script per experiment (`python experiments/expN_*.py A|B`); `run_all.sh` runs them in four parallel chains |
| `inference_service/` | FastAPI prototype (`app.py`), artifact export, load test |
| `gateway/` | Spring Boot gateway (Maven project, Java 8) |
| `results/`, `results/complements/` | every table behind the article (CSV / JSON) |
| `models/` | saved XGBoost and LSTM models, scalers, conformal quantiles (Random Forest files omitted for size) |

## Data (not included, public)
* Appliances Energy Prediction: <https://doi.org/10.24432/C5VC8G> → `data/energydata_complete.csv`
* Individual Household Electric Power Consumption: <https://doi.org/10.24432/C58K54> → `data/household_power_consumption.txt`
* ElectricityLoadDiagrams20112014: <https://doi.org/10.24432/C58C86> → `data/eld/LD2011_2014.txt`

## Reproduce
```
pip install -r requirements.txt            # Python 3.13, CPU only
jupyter nbconvert --to notebook --execute --inplace EnergyTwin_Etape1_model_comparison.ipynb
bash experiments/run_all.sh                # needs models/ created by the notebook above
python experiments/exp14_cost_sensitivity.py A   # and B; same for exp15_dlinear.py, exp16_revision_extras.py
python inference_service/export_artifacts.py && python inference_service/load_test.py
jupyter nbconvert --to notebook --execute --inplace EnergyTwin_Etape1_complements.ipynb
```
Seeds: 42, 7, 123, 2024, 31337. Library versions: `requirements.txt` and `results/environment_versions.json`.
All runs were executed on one Windows 11 machine (Intel Core i7-13620H, 15.7 GB RAM); they were not repeated in a clean
environment or on other hardware.

## Before depositing (Zenodo)
* choose a licence (e.g. MIT for the code) and add a `LICENSE` file;
* add the DOI of the archive to the article (`% TODO` in the reproducibility paragraph).
