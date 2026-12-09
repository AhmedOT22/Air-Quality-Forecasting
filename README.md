# Toronto Air Quality Outlook

[![Forecast tests](https://github.com/AhmedOT22/Air-Quality-Forecasting/actions/workflows/tests.yml/badge.svg)](https://github.com/AhmedOT22/Air-Quality-Forecasting/actions/workflows/tests.yml)

**A 7-day air-quality outlook for Toronto that says what to expect, how sure it is,
and when to change your plans.**

Python · pandas · scikit-learn · Streamlit · GitHub Actions

**[Open the live dashboard](https://air-quality-forecasting1111.streamlit.app/)** · [Read the analysis notebook](AirQuality.ipynb)

![Dashboard: the 7-day outlook with likely range, chance of poor air and guidance](docs/images/dashboard.png)

## The problem

People with asthma, parents, coaches and outdoor workers plan days ahead, but
official air-quality forecasts in Canada look only about two days out. This project
forecasts the daily Air Quality Index (AQI) at the Toronto West monitor **1 to 7 days
ahead** and turns each forecast into a decision aid:

- a **forecast** and the **range** the real value should fall in 9 days out of 10;
- the **chance** the day ends above AQI 50 (Moderate) or 100 (unhealthy for
  sensitive groups);
- a plain **flag**: no elevated-AQI flag, heads-up, or unhealthy-air alert.
  An unflagged outlook is not a safety assurance.

It refreshes itself twice a day, records every forecast permanently, and scores each
one once the real value is known.

**Live dashboard:** [air-quality-forecasting1111.streamlit.app](https://air-quality-forecasting1111.streamlit.app/) (Streamlit
Community Cloud, running `app.py`).
**Notebook:** [`AirQuality.ipynb`](AirQuality.ipynb) renders directly on GitHub.

**Start here:** the [notebook](AirQuality.ipynb) tells the whole story with charts.
The **latest live outlook** is in
[`reports/operational/`](https://github.com/AhmedOT22/Air-Quality-Forecasting/tree/data/reports/operational)
on the `data` branch.

## Results

The model was chosen on 2024–2025 and evaluated on the **2026 retrospective
period** (January 1–November 9, with models scored on the same days). The final
selection rule excludes 2026, but earlier design experiments inspected it, so
this is not a perfectly blind holdout:

| Days ahead | This model | Previous model | Naive guess | Less error than naive | Right AQI category |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | **8.5** | 11.6 | 15.4 | **45%** | **85%** (naive 71%) |
| 3 | **10.6** | 12.6 | 16.8 | **37%** | **78%** (naive 68%) |
| 5 | **11.5** | 13.0 | 16.8 | **32%** | **79%** (naive 69%) |
| 7 | **11.6** | 12.9 | 17.9 | **35%** | **79%** (naive 68%) |

Errors are the average miss in AQI points (lower is better). The naive guess is "same
as the latest known day", the standard benchmark a forecast has to beat. Each
horizon is scored on 275–286 days: a forecast needs only the latest final AQI, so
about 3% of days cannot be forecast.

**As a decision aid (2026):**

- **Flags caught 81% of days above AQI 50**, 82% one day ahead. Under half of
  one-day flags and about a third of longer-range flags were right, so a flag means "poorer
  air is plausible, check again tomorrow"; no flag does **not** guarantee safe air.
- **The chances mean what they say:** when the outlook gave a 25–50% chance of
  exceeding 50, it happened 34% of the time; above 75%, 78% of the time.
- **The likely range held** 89–92% of outcomes at every horizon.
- **Days above 100:** all four got a heads-up flag, but none got the stronger
  above-100 alert at any horizon, because the model forecast about 78 on the worst
  smoke days (see Limits).

## What the study found

**1. Better inputs beat better algorithms.** Each step up this ladder is a new
input, not a fancier model. Readings already in hand and a weather forecast cut error
by 15% against the previous model; swapping the model type alone changed it by 2–4%.

![Average error on the validation years for each candidate](docs/images/model-ladder.png)

**2. Wind, heat and season explain ordinary days.** Among days with valid
AQI, 46% of calm days exceed AQI 50, versus 10% of windy days. Southerly-wind
days average about 12 AQI points higher than northerly-wind days; this does not
prove causation. Forecast weather is an important input from two days ahead.

![Poor-air days by wind speed, wind direction and temperature](docs/images/weather-drivers.png)

**3. Tomorrow depends on today's fine particles.** The latest day's PM2.5 is known
before its final AQI is (ozone is averaged past midnight). Using it cut one-day error
by about 19%.

**4. Smoke coincides with almost every extreme day, and is the limit.** 15 of the
19 days above AQI 100 since 2020 had smoke reported at Pearson airport that day or
the day before. Smoke arrives from hundreds of kilometres away, so local readings show it at
most a day ahead.

![2026 one-day forecasts against observed AQI](docs/images/forecast-vs-observed.png)

**5. A smoke forecast is the next real gain.** Adding the European CAMS air-quality
forecast cut back-test error further (9.3 against 10.7), but its archive only keeps
near-term values, so that figure is an upper bound. It runs live as a challenger, and
the refresh records real CAMS forecasts by lead time so honest evidence builds up.

## How it works

```text
 Pollution (NAPS, Air Quality Ontario)      Weather (Environment Canada)
 Weather forecasts by lead time, CAMS air-quality forecasts (Open-Meteo)
                              │
          Validated, checksummed, locked dataset
                              │
   Compare candidates (2024–25) → tune → freeze → test once (2026)
                              │
   Likely range · chance of AQI above 50 / 100 · flag cut-offs
                              │
   GitHub Actions, twice daily: refresh data, issue the outlook,
   record it permanently, score earlier forecasts
                              │
                    Streamlit dashboard
```

**Engineering highlights**

- **No look-ahead leakage.** Every input is something known when the forecast is
  issued, and the back-test uses the weather forecast as it stood 1–7 days earlier.
  Tests check that changing future values never changes a past forecast.
- **Honest selection.** Candidates are compared on later years in order, the winner
  is frozen, and the test year is scored once. An input that cannot be verified from
  archives (CAMS) is reported as an upper bound and cannot be selected.
- **Reproducible.** The dataset is checksummed and locked; one command regenerates
  every report byte for byte.
- **Built for production.** Each forecast is recorded once and never overwritten,
  unready inputs block publication instead of reusing old data, and each forecast
  carries a model version that changes only when the model does.
- **Tested.** Automated unit, integration and dashboard checks; CI re-runs the pipeline and the notebook.

## Run it

Python 3.11, from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

```bash
streamlit run app.py                 # open the dashboard
python -m airquality pipeline        # train, calibrate, score decisions, explain (~2 min)
python -m unittest discover -s tests # run the test suite
```

Everything goes through one entry point, `python -m airquality <command>`:

| Command | What it does |
| --- | --- |
| `pipeline` | Runs `train`, `intervals`, `decisions` and `explain` in order |
| `train` | Compares candidates, tunes and freezes the winner, tests it on 2026 |
| `intervals` | Calibrates the 90% likely range |
| `decisions` | Chances of exceeding AQI 50 and 100, flag cut-offs and their scores |
| `explain` | Measures what each horizon's forecast relies on |
| `data`, `lock` | Re-download the sources and rebuild the dataset; freeze it for modelling |
| `refresh` | The scheduled job: issue today's outlook and score earlier ones |
| `notebook` | Re-runs `AirQuality.ipynb` in place (needs `requirements-dev.txt`) |

## Project layout

| Path | Purpose |
| --- | --- |
| [`AirQuality.ipynb`](AirQuality.ipynb) | The analysis: drivers of air quality, model choice, results, decisions. Reads saved results only |
| `airquality/sources.py`, `naps_aqi.py`, `extend.py`, `aqi.py` | Download pollution and weather data; calculate the daily AQI |
| `airquality/forecast_inputs.py` | Weather forecasts by lead time and CAMS air-quality forecasts |
| `airquality/contract.py` | Validate and lock the dataset |
| `airquality/features.py`, `training.py` | Leak-free inputs; candidate comparison, tuning and the test |
| `airquality/uncertainty.py`, `decisions.py`, `explain.py` | Likely range; chances and flags; what the model relies on |
| `airquality/operations.py` | Scheduled refresh: issue, record and score forecasts |
| `app.py`, `airquality/dashboard_data.py` | Streamlit dashboard |
| `data/processed/` | Locked dataset and forecast archives |
| `reports/` | Saved results: `model/`, `uncertainty/`, `decisions/`, `explain/`, and a bundled copy of the live `operational/` ledger |
| `tests/`, `docs/` | Test suite; guides and reference notes |

## Limits

- **Smoke.** The outlook cannot see wildfire smoke coming more than a day ahead. In
  wildfire season, no flag a few days out is not reassurance; follow official smoke
  advisories.
- **Few extreme days.** Only four days exceeded AQI 100 in the test year, so
  statistics about them are indicative.
- **One monitor.** Forecasts cover Toronto West, with weather from Pearson airport
  about 8 km away. Recent Ontario readings are provisional.
- **Not an official index.** The AQI is rebuilt with US EPA 2024 rules from four
  pollutants. It is not Canada's AQHI or health advice.
- **Live record is still short.** The 2026 results are a back-test. Live accuracy
  appears on the dashboard once each horizon has 30 scored forecasts.

## Documentation

- [Data](docs/data.md): sources, what is collected and how to rebuild it
- [Modelling](docs/modelling.md): candidates, selection protocol, results, decisions
- [Operations](docs/operations.md): the scheduled refresh, the forecast ledger, deploying the dashboard
- Reference: [AQI calculation](docs/reference/aqi_calculation.md) ·
  [data contract](docs/reference/data_contract.md) ·
  [Ontario extension](docs/reference/ontario_extension.md) ·
  [source comparison](docs/reference/source_comparison.md)

**Data:** pollution (NAPS) and weather data from Environment and Climate Change Canada,
under the [Open Government Licence – Canada](https://open.canada.ca/en/open-government-licence-canada);
2025-onward pollution data from the Government of Ontario
([Air Quality Ontario](https://www.airqualityontario.com/), subject to its
[terms and disclaimer](https://www.airqualityontario.com/science/disclaimer.php));
weather and air-quality forecasts from [Open-Meteo](https://open-meteo.com/) (CC BY 4.0),
including CAMS data from the Copernicus Atmosphere Monitoring Service.

**Licence:** code under the [MIT License](LICENSE); data remains under its sources' terms.

Developed by [Ahmed Ouazzani](https://github.com/AhmedOT22).
