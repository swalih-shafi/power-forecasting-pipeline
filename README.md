# FPV — Fair Price Value Pipeline

## 1. Project Overview

A daily forecasting pipeline that produces fair value estimates for the German power market (DE-LU bidding zone). The system ingests public data, generates Day-Ahead price forecasts, and translates them into prompt curve trading views. The main output is a PDF trading report with fair values, directional bias, and AI-generated market commentary.

---

## 2. Project Structure

```
FPV/
├── run.py                  # Pipeline entrypoint
├── setup.py                # Interactive .env setup
├── requirements.txt        # Python dependencies
├── src/                    # Source modules
├── data/
│   ├── raw/                # Raw ENTSO-E data
│   └── processed/          # Cleaned datasets
├── outputs/                # Generated reports
│   └── supporting/         # Diagnostic files
├── archives/               # Historical reports
└── logs/                   # Execution logs
```

---

## 3. Data Sources

All data is sourced from the **ENTSO-E Transparency Platform** (public, free API key required).

| Data Type | Granularity | API Method |
|-----------|-------------|------------|
| Day-Ahead Prices | Hourly | `query_day_ahead_prices` |
| Actual Load | Hourly | `query_load` |
| Wind Generation (Onshore) | Hourly | `query_generation` (B19) |
| Wind Generation (Offshore) | Hourly | `query_generation` (B18) |

The above endpoints correspond directly to the ENTSO-E Transparency Platform endpoints documented in the [official Postman collection](https://documenter.getpostman.com/view/7009892/2s93JtP3F6).

**Timezone handling:** All data is stored with UTC timestamps internally. Local timestamps (Europe/Berlin) are preserved for reference.


For Postman documentation, the relevant endpoints are:

```
# Day-Ahead Prices
GET /api?documentType=A44&in_Domain={EIC}&out_Domain={EIC}&periodStart={YYYYMMDDHHMM}&periodEnd={YYYYMMDDHHMM}

# Actual Total Load
GET /api?documentType=A65&processType=A16&outBiddingZone_Domain={EIC}&periodStart={YYYYMMDDHHMM}&periodEnd={YYYYMMDDHHMM}

# Actual Generation Per Type
GET /api?documentType=A75&processType=A16&in_Domain={EIC}&periodStart={YYYYMMDDHHMM}&periodEnd={YYYYMMDDHHMM}
```

Where `{EIC}` for Germany is `10Y1001A1001A83F`.

---

## 4. Setup Instructions

```bash
# Create virtual environment
python -m venv .venv

# Activate environment
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\Activate.ps1     # for Windows PowerShell
# .venv\Scripts\activate.bat     # for Windows CMD

# Install dependencies
pip install -r requirements.txt

# Configure API keys (interactive)
python setup.py
```

**Required keys:**
- `ENTSOE_API_KEY` required. Get one free at [transparency.entsoe.eu](https://transparency.entsoe.eu/)
- `OPENAI_API_KEY` optional. Used for AI market commentary. Falls back to template if not provided.

---

## 5. Running the Pipeline

```bash
python run.py
```

**What happens:**
1. Data is ingested from ENTSO-E (or loaded from cache if current)
2. Quality checks are performed on all datasets
3. Features are engineered and models generate forecasts
4. Fair values are calculated for week/month baseload
5. AI commentary is generated (if API key configured)
6. Outputs are written to `outputs/` and archived to `archives/`

---

## 6. Outputs

| File | Description |
|------|-------------|
| `daily_forecast_YYYY-MM-DD.pdf` | Trader-ready report with fair values, bias, and commentary |
| `submission_YYYY-MM-DD.csv` | Out-of-sample predictions (timestamp, y_pred) |
| `outputs/supporting/` | Diagnostic files (QA report, metrics, plots, prompts) |

**Retention policy:**
- Previous day's outputs are automatically archived to `archives/`
- Same-day reruns overwrite in place
- Supporting files are always overwritten

---

## 7. Notes

- **Daily batch system**: designed for once-daily execution, not real-time
- **Single-market prototype**: German market only (DE-LU bidding zone)
- **Decision-support tool**: fair values for reference, not automated trading signals

