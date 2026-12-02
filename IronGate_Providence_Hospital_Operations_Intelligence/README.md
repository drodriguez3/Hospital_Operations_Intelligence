# IronGate | Providence Hospital Operations Intelligence
Independent synthetic demonstration, not affiliated with Providence. No real patient data, credentials or external APIs. Not for clinical decisions.

## Run on Windows PowerShell
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Upload extracted files (including .streamlit) to a private GitHub repository. Deploy app.py on Streamlit Community Cloud. Suggested repository: irongate-providence-hospital-operations. Do not upload real healthcare data.

## Demo walkthrough
1. Executive Overview: select a hospital and period, examine census and admissions.
2. Ask Your Data: try “Which hospitals have highest occupancy?”, “Forecast demand”, “Length of stay risk”, “Emergency admissions”.
3. Ask Your Knowledge: search “discharge barriers” or “staffing review”.
4. Predictive Intelligence: review historical holdout metrics, illustrative 14-day forecast from January 2026, adjust prolonged-stay threshold.
5. Copilot: combine structured analytics and retrieved fictional guidance.
6. Technology & Value: explore architecture and illustrative bed-day scenario.

## Data and evaluation
250,000 synthetic inpatient encounters, 50 fictional hospitals, 10 departments, 2024–2025, 15 fictional operational documents. Census derived from simulated admission/discharge dates; opening census zero. Emergency admissions are not total ED visits. Forecasting uses calendar and hospital size features; gradient boosting evaluated on 9,200 hospital-days July–December 2025 (MAE 1.9558 vs historical hospital mean 2.2770). Logistic regression uses synthetic age, acuity, prior visits and emergency indicator; training excludes stays not completed before cutoff. Holdout 55,091 encounters, ROC AUC 0.9059, Brier 0.1102. Synthetic signal deliberately generated; not evidence of real-world performance. Forecast is an illustrative historical scenario, not a current forecast. Risk queue is retrospective and not for clinical use. No temporal leakage from outcome features is intended. Production requires data validation, governance, model calibration, subgroup evaluation and independent clinical/operational review.

Cortex Analyst, Search and Agents are simulated with bounded keyword routing, TF-IDF and deterministic combination. No live Snowflake integration. Actual sklearn models train on startup. Engine smoke tests and Python compilation passed; Streamlit browser runtime not tested because Streamlit is absent in build environment.
