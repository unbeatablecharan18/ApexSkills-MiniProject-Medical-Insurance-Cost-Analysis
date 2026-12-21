# InsuraLens AI 2.0

A local educational medical charge estimation and analytics application, extending the original medical insurance cost analysis notebook. The original files are retained at the repository root.

## Quick start (Windows)
- Python 3.12 or 3.13, internet for first-time package installation, and sufficient disk space for a virtual environment.
- From the repository root double-click `START-INSURALENS.bat` (or `v2/start.bat`).
- Open **http://127.0.0.1:8000**. The first run trains the model and retains the trusted generated artifact in `v2/artifacts/model.joblib`.
- Built React frontend included; Node.js is not needed for launch.
- Stop the server with Ctrl+C. Restart using the same batch file.
- Local API binds to loopback only. Do not expose it publicly; there is no production authentication or multi-user isolation. Do not enter real patient data.

Linux/macOS: from `v2`, run `bash start.sh`.

## Components and workflow

React + Tailwind CSS → FastAPI → scikit-learn pipeline → SQLite opt-in history. No AWS, no paid API. Original CSV is the only training data. The frontend provides:

- Overview with real dataset and model metrics.
- Single profile estimate, nominal 90% conformal prediction range, warnings for out-of-training-range values.
- Individual exact six-feature single-reference Shapley decomposition (64 coalitions); each coalition recomputes derived features. Contributions add up to the difference from the reference prediction. Not the SHAP library, not causal, and reference choice can change the interpretation.
- What-if comparison of hypothetical inputs, not a causal intervention estimator.
- Model cross-validation comparison, retrospective test scatter, high-charge errors and permutation feature importance.
- Subgroup error and interval coverage audit with counts, MAE, RMSE, residual bias. This is diagnostic, not a fairness certification.
- CSV batch prediction up to 500 profiles, row errors, and heuristic input drift indicators.
- Opt-in local history, clear history, CSV exports and downloadable PDF model evaluation report.

## Machine learning and uncertainty

1. Validate original schema, clean duplicates and check categorical/numeric validity.
2. Reproduce the original 80/20 holdout split (seed 42), then split the development partition into fitting and calibration subsets (seed 43). The 268-row historical test set was already seen in V1; it is **not** an untouched external test set.
3. Use 5-fold shuffled cross-validation (seed 44) on fitting data only, bounded hyperparameter grids, consistent RMSE selection. No tuning on the calibration or historical test data.
4. Compare Mean baseline, Linear, Polynomial, Ridge, Lasso, Elastic Net, Decision Tree, Random Forest, Gradient Boosting, and HistGradientBoosting. Advanced XGBoost and CatBoost were also trained and verified in a separate 12-candidate run (see below). The default remains the smaller 10-candidate environment because Gradient Boosting won both runs. Select lowest CV RMSE, then use its already-refitted fitting-data model.
5. Use the separate calibration set to estimate a finite-sample split-conformal absolute-residual radius at 90% nominal marginal coverage. Clip negative estimates/lower bounds to zero. Audit actual coverage on the historical test set. Coverage is not guaranteed under distribution shift or for individuals/subgroups.
6. Save fitted pipeline and metrics; evaluate global permutation importance and subgroup residuals on historical test data. Positive bias = underprediction.
7. All raw-feature engineering is centralized in the fitted model pipeline. No user-supplied serialized models are accepted.

The dataset is small (1,337 cleaned records), US-style regions, USD charges, unknown external representativeness. It cannot establish actual insurance premiums, clinical risk, eligibility, or causal effects. Never use the results as underwriting decisions or medical advice. External validation with a larger, documented representative dataset remains necessary. Input drift compares submitted profiles against fitting data with heuristic thresholds; observed charges are needed for actual model-performance monitoring. Demographic audits do not justify differential pricing.

## Developer commands

From `v2`:
```sh
python -m pip install -r requirements.txt
python -m insuralens.train
python -m unittest discover -s tests -v
python -m uvicorn insuralens.api:app --host 127.0.0.1 --port 8000
```
If editing the frontend, install Node 22.13+ or 24+, then run `cd frontend && npm ci && npm run build`. For development, `npm run dev` proxies the API to port 8000.

Optional advanced candidate run:
```sh
python -m pip install -r requirements-extra.txt
python -m insuralens.train --extra
```
This retrains with XGBoost and CatBoost added to the same fitting/CV procedure. The local report and model are replaced only after training completes. Keep the extras installed if the selected model requires them. To return to the standard 10-candidate run, run `python -m insuralens.train` again.

To retrain after dataset/model-code changes, use the training command before starting the server. Generated local models are not committed; the startup script trains on first use. Do not load arbitrary untrusted joblib files. Dependencies are pinned for the verified core environment; install from PyPI. Initial setup on Windows was not run here.

### Tests

The automated suite tests schema/dataset, model selection, prediction interval and Shapley additivity, invalid inputs/OOD warning, opt-in history, batch validation/drift, PDF and frontend. The optional browser test uses Playwright and Chromium:
```sh
python -m pip install playwright
python -m playwright install chromium
python tests/browser_smoke.py
```
If using a system Chromium, set CHROMIUM_PATH to its executable. The test starts an isolated server and history DB. It needs the locally trained model and prebuilt frontend. The port 8765 must be free.

### CSV schema
```csv
age,sex,bmi,children,smoker,region
35,female,27,1,no,northeast
52,male,31,2,yes,southwest
```

### Local data and privacy

Only explicitly saved predictions persist in `artifacts/history.sqlite3`. Clear history in UI (or delete the SQLite file after stopping the server). Batch data is processed in memory, not persisted. Do not upload patient identifiers. Server does not accept unknown extra fields. PDF contains aggregate audit metrics, not profiles.

### Project layout

- `insuralens/model.py`: shared feature engineering and Shapley explanation
- `insuralens/train.py`: regression training, tuning, report generation
- `insuralens/api.py`: API, SQLite, reports, static app
- `frontend/src/`: React/Tailwind UI
- `frontend/dist/`: compiled local frontend
- `artifacts/metrics.json`: verified default training audit snapshot; updated when retraining
- `artifacts/extra-model-audit.json`: 12-candidate optional run audit snapshot
- `tests/`: automated and browser tests
- `start.bat`, `start.sh`: local startup
