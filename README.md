# EnergyTwin (`v2`) — Risk-Conditioned Asymmetric Conformal Prediction for Extreme Residential Energy Demand

Companion code, audited results, IEEE manuscript, and microservice prototype for:

> **Risk-Conditioned Asymmetric Conformal Prediction for Uncertainty Quantification in Extreme Residential Energy Demand**  
> Hossam Nazih, Mouad Agdouz, Zahira Bennaqt — 5IIR, École Marocaine des Sciences de l'Ingénieur (EMSI), Marrakech, Morocco (2026)

Compiled article: [`EnergyTwin_Article_IEEE_v2.pdf`](EnergyTwin_Article_IEEE_v2.pdf)

---

## Repository Structure

```text
EnergyTwin_Projet/
├── EnergyTwin_Article_IEEE_v2.pdf   # Final compiled 8-page IEEE conference paper
├── README.md                        # Project overview, reproduction, and build guide
├── requirements.txt                 # Python dependencies
├── .gitignore
├── v2/                              # Leakage-free v2 experimental pipeline
│   ├── core_v2.py                   # Completed-hour loaders, 55/15/15/15 splits, A/B/C window generator
│   ├── exp0_audit_and_baseline.py   # Persistence, seasonal baselines, boundary leakage checks
│   ├── exp1_fair_benchmark.py       # Controlled 8-family ML/DL benchmark + DM tests + block bootstrap
│   ├── exp2_transforms_and_losses.py# Target scaling (raw/std/log1p) + 8 losses incl. L_PAR
│   ├── exp3_pa_acp.py               # PA-ACP (Risk Groups, Continuous, Rank + Asym, Recency) + baselines
│   ├── exp4_multitask_gru.py        # Joint regression + peak-risk Multi-Task GRU evaluation
│   └── exp5_virgin_holdout.py       # Zero-retuning transfer on 3 unseen UCI ELD clients
├── results_v2/                      # Timestamped prediction CSVs (*_preds.csv), summaries, frozen config
├── figures_v2/                      # Vector PDF figures included in the IEEE article
├── article_build/                   # Modular IEEE LaTeX source (main_v2.tex, IEEEtran.cls, sections/)
├── verification/                  # Independent prediction & metric consistency audit script + pass log
├── inference_service/               # Companion FastAPI inference prototype + load test
├── gateway/                         # Companion Spring Boot API gateway (Maven / Java 8)
├── models/                          # Saved reference artifacts loaded by inference_service/
├── data/                            # Local UCI datasets (gitignored; download links below)
└── archive_v1/                      # Pre-revision baseline notebooks, scripts, results, and v1 paper
```

---

## Public Datasets (Excluded from Git)

Download the raw UCI datasets into `data/` before running the pipeline from scratch:

1. **Appliances Energy Prediction** (`data/energydata_complete.csv`) — UCI DOI: `10.24432/C5VC8G`
2. **Individual Household Electric Power Consumption** (`data/household_power_consumption.txt`) — UCI DOI: `10.24432/C58K54`
3. **ElectricityLoadDiagrams20112014 (ELD)** (`data/eld/LD2011_2014.txt`, automatically downloaded if missing by `v2/exp5_virgin_holdout.py`) — UCI DOI: `10.24432/C58C86`

---

## Python Setup

Tested on Windows 11 with `.venv` (`numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `lightgbm`, `tensorflow`/`keras`, `matplotlib`):

```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

---

## Reproduce Pipeline & Verify Results

Run from `EnergyTwin_Projet/` in order:

```powershell
.\.venv\Scripts\python.exe -u v2\exp0_audit_and_baseline.py
.\.venv\Scripts\python.exe -u v2\exp1_fair_benchmark.py
.\.venv\Scripts\python.exe -u v2\exp2_transforms_and_losses.py
.\.venv\Scripts\python.exe -u v2\exp3_pa_acp.py
.\.venv\Scripts\python.exe -u v2\exp4_multitask_gru.py
.\.venv\Scripts\python.exe -u v2\exp5_virgin_holdout.py
.\.venv\Scripts\python.exe verification\verify_results.py --results results_v2 --log verification\verification_pass.log
```

## Compile the IEEE PDF

From `article_build/`:

```powershell
tectonic main_v2.tex
Copy-Item main_v2.pdf ..\EnergyTwin_Article_IEEE_v2.pdf -Force
```

