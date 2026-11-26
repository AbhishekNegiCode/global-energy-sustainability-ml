# Global Energy Consumption and Sustainable Development

A beginner-friendly Google Colab project combining global energy analysis, India's energy transition, and three independent machine-learning tasks. The notebook includes explanations, computed interpretations, charts, model comparisons and a presentation guide.

## Files

- `Global_Energy_Sustainability_ML_Project.ipynb`: complete notebook with saved execution outputs.
- `requirements.txt`: Python dependencies (Colab normally supplies these).
- `owid-energy-data.csv`: the original energy dataset supplied in this folder, unchanged.
- `owid-co2-data.csv`: supplementary OWID national CO₂ dataset, downloaded for reproducible local execution.

## Run in Google Colab

1. Open [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook**, and upload the `.ipynb` file.
2. In Section 3 choose a loading mode:
   - `DATA_SOURCE = "upload"`: running the cell opens `files.upload()`; select the energy CSV.
   - `DATA_SOURCE = "url"`: pandas reads the energy CSV directly from OWID, with the official GitHub CSV as a fallback if the requested endpoint fails.
   - Default `"auto"`: use a local `owid-energy-data.csv` if present, otherwise download it.
3. Leave `USE_CO2_SUPPLEMENT = True` for the requested national CO₂ analysis. The notebook downloads supplementary data automatically. You can instead upload `owid-co2-data.csv` through Colab's Files panel before running.
4. Select **Runtime → Run all**. No GPU is required. If the upload picker is active, choose your file to continue.
5. Read the active emissions scope and common comparison year printed in Sections 6–7. Saved outputs are from validation data; a new download can produce different results.
6. Save your executed copy and keep both CSVs to reproduce the exact inputs.

Local execution: install `requirements.txt` in a virtual environment and open the notebook using Jupyter. Jupyter itself is only needed for local interactive use, not Colab.

## Dataset sources and the CO₂ distinction

- [OWID Energy overview](https://ourworldindata.org/energy)
- [Energy CSV](https://owid-public.owid.owid.io/data/energy/owid-energy-data.csv)
- [Energy codebook and upstream sources](https://github.com/owid/energy-data/blob/master/owid-energy-codebook.csv)
- [OWID CO₂ repository and definitions](https://github.com/owid/co2-data)
- [CO₂ CSV](https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv)

The supplied energy file has no `co2_per_capita`. Its `greenhouse_gas_emissions` is electricity-generation lifecycle GHG, measured in million tonnes CO₂-equivalent. It must not be called national CO₂. The notebook optionally joins only `co2` and `co2_per_capita` from OWID CO₂ using country/year keys. National CO₂ covers fossil fuels and industry, excluding land-use change.

If supplementation is disabled or unavailable, the notebook explicitly switches to electricity lifecycle GHG per person and updates labels and interpretations. That alternative demonstrates the same ML methods but cannot answer the original national-CO₂ question. A file lacking both usable emissions measures produces an actionable error rather than fabricated results.

Consult upstream source attribution and licensing when redistributing data. These are different source releases; incomplete joins and reporting differences are discussed in the notebook.

## Objectives and methodology

Inspect schema, units, years, missingness and duplicates; separate country/territory rows from aggregates; quarantine conflicting duplicate keys; preserve valid extremes; derive safe per-person indicators and adjacent-year growth. Plot 12 requested EDA views, common-year country comparisons, correlation, IQR flags and distributions. Inspect India separately and relate measured patterns to SDGs 7 and 13 without implying causal policy effects.

**Regression:** Linear Regression, Decision Tree and Random Forest, with a mean baseline. Train on earlier years, test on later years; compare MAE, MSE, RMSE and R², residuals and tree importances.

**Classification:** Logistic Regression, Decision Tree and Random Forest, with a majority baseline. Split a single-year cross-section by country before calculating training quantile thresholds. Compare accuracy, macro precision/recall/F1, reports, confusion matrices and tree importances. Exclude renewable components and near-complementary fossil share to reduce target leakage.

**Clustering:** common-year indicators, median imputation, StandardScaler, K-Means, geometric elbow selection, silhouette diagnostics and two-dimensional PCA. Explain clusters from observed means and standardized profiles, and show country membership.

Supervised preprocessing and redundant-feature filtering are fit on training data only. No country identifiers are model features. Outputs are observations or explicitly labelled model estimates; no numerical conclusions are hard-coded.

## Limitations

Missing coverage, source revisions, reporting differences, skew, historical territories, small classification samples and repeated country panels limit conclusions. Regression uses same-year input indicators and does not test genuine forecasting or unseen-country generalization. Model ranking uses one exploratory test split. Clusters are sensitive to scaling, imputation and feature choice. Energy quantity is not a direct measure of affordability or household access; correlations and feature importance do not prove causation.

## Validation

Notebook JSON was checked with `nbformat.validate`, every code cell was compiled, and all code cells were executed in order against the supplied energy CSV with the real OWID CO₂ supplement. The energy-only electricity-GHG fallback also completed all three ML tasks. Validation ran locally; the Colab upload dialog itself requires an interactive Colab session.

Input SHA-256 checksums:

- `owid-energy-data.csv`: `77b3db513f02f5fffb69fe02832907ce70b01d3906fc2c5dd40fa47e3ee7d0f3`
- `owid-co2-data.csv`: `300fb68fe6b0d514ed7f5cf773df77d7e24a495438d84b76e2f39eba1584a0f7`

## Streamlit dashboard

An interactive dashboard now accompanies the notebook. Start it from this project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, activate with `.venv\Scripts\activate`. Open the local URL printed by Streamlit (normally `http://localhost:8501`). No GPU, API key or online dataset download is required when the included CSVs are present.

### Dashboard views

- **Overview:** World snapshot, historical trends, renewable leaders and solar/wind growth.
- **Country explorer:** multi-country trends, shared-year comparisons, relationship scatterplots and CSV downloads.
- **India transition:** demand, per-person emissions, renewable/fossil shares, solar/wind and downloadable observations.
- **Machine learning:** run regression, classification or clustering on the loaded data; inspect metrics, residuals, confusion matrices, feature importance, PCA and country-level results.
- **Data & methodology:** cleaning audit, missingness, coverage, source references and notebook download.

The sidebar comparison year changes rankings, classification and clustering. Regression retains the full chronological split since 1990. Recommended year selection follows the notebook's coverage rule. Results are cached and invalidated when the data or experiment settings change. The app starts with bundled files; optional sidebar uploads replace them for the current session. Disable the CO₂ supplement to inspect the explicitly labelled electricity-GHG alternative.

The dashboard uses native Streamlit controls and Altair hover/zoom charts; the original notebook retains Matplotlib. Model parameters, splits and leakage safeguards follow the notebook. A geometric elbow selects cluster count, with an optional manual override for exploration. Training/in-sample classification estimates are labelled separately from test results.

### Dashboard source files

- `app.py`: dashboard layout, filters, charts, downloads and cached experiments.
- `energy_dashboard.py`: data validation/cleaning, metadata and model training functions.
- `.streamlit/config.toml`: dashboard theme and server settings.
- `tests/test_dashboard.py`: cleaning checks and Streamlit AppTest interaction/model smoke tests.

Run tests after installing dependencies:

```bash
python -m unittest discover -s tests -v
```

### Optional deployment

Deploy on a host that runs Python/Streamlit, such as Streamlit Community Cloud. Use `app.py` as the entry point and include `energy_dashboard.py`, `requirements.txt`, `.streamlit/config.toml`, and both OWID CSVs. The notebook is optional for hosting; its download button appears only when the file is present. A static web host cannot run this Python app. This project has not been publicly deployed.

Dashboard validation: all four unittest/AppTest checks passed, including all five views, all three ML experiments, empty country selection, CO₂ fallback labelling, train/test ordering, and result invalidation after a year change. The overview was also visually checked in a narrow browser window. Tests ran with Streamlit 1.63.0, pandas 2.3.3, Altair 6.2.2 and scikit-learn 1.9.1.
