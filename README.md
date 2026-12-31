# Electricity Consumption Analyzer

A dataset, a trained machine-learning model and a Streamlit web app for household electricity use in Sukkur (SEPCO area), Pakistan. Units are turned into rupees with the NEPRA domestic tariff.

> **The households and meter readings are simulated.** Only the weather is real. Use this to explore and demonstrate, and validate it on real meter data before relying on it.

## Run the app

```bash
cd electricity-analyzer
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501. The dataset and trained model are included. Built on Python 3.13. On Python 3.14 the app retrains the model once, the first time a page needs it, which takes a few minutes.

| Page | What it does |
|---|---|
| Dashboard | Trends, appliance split, the 200-unit cliff and a season heatmap across 200 homes |
| Household analyzer | One home's bills, unusual days, appliance split and forecast |
| Predict & save | Describe any home to get units, bill, a 12-month outlook and savings ideas |
| Analyze my bills | Type your 12-month history or upload a CSV |
| Bill calculator | Line-by-line bill and a slab chart |
| Model performance | Test scores, diagnostics and what drives usage |

### CSV upload format

Use a `date` column plus either `units` (usage) or `reading` (cumulative meter reading). Rows must be daily or monthly. With `reading`, each row's usage is the difference from the row before.

```csv
date,reading
2026-09-01,12450
2026-10-01,12712
2026-11-01,12890
```

## Dataset

| File | Contents |
|---|---|
| `data/electricity_consumption.csv` | 213,000 daily rows: 200 homes, 1 Jan 2024 to 30 Nov 2026 |
| `data/households.csv` | One profile per home |
| `data/weather_sukkur.csv` | Daily weather from the [Open-Meteo](https://open-meteo.com) archive (CC BY 4.0) |

| Columns | Meaning |
|---|---|
| `date`, `household_id` | Row key (`SKR-001` to `SKR-200`) |
| `income_group`, `area_type` | low / middle / upper; urban / semi-urban / rural |
| `feeder_category` | Load shedding: low-loss (rare), medium-loss (about 6 to 8 h/day), high-loss (about 12 to 15 h/day) |
| `family_members`, `house_size_sqyd`, `rooms`, `sanctioned_load_kw` | The home and its connection |
| `ceiling_fans`, `dc_fans`, `air_coolers`, `inverter_acs`, `non_inverter_acs`, `ac_hours_per_day`, `ac_setpoint_c` | Cooling (`dc_fans` is part of `ceiling_fans`) |
| `led_bulbs`, `refrigerators`, `deep_freezer`, `water_pump`, `washing_machine`, `iron`, `tv_count`, `electric_geyser`, `room_heater`, `ups` | Appliances (count, or 0/1) |
| `temp_max`, `temp_min`, `temp_mean`, `apparent_temp_max`, `humidity` | Weather (°C, %) |
| `is_weekend` (Sunday), `is_ramadan`, `is_eid`, `load_shedding_hours` | Calendar and outages |
| `units_kwh` | **Target:** units used that day |
| `ac_kwh`, `fans_coolers_kwh`, `fridge_freezer_kwh`, `lighting_kwh`, `water_pump_kwh`, `other_kwh` | Appliance split, adding up to `units_kwh` apart from rounding. Never a model input |
| `is_anomaly`, `anomaly_type` | Injected faults: `appliance_fault`, `pump_left_running`, `unusual_drop` |

## Model

Gradient boosting (scikit-learn `HistGradientBoostingRegressor`, Poisson loss) predicts daily units from the home profile, weather, calendar and load shedding. Monotonic constraints stop "what if" answers from going the wrong way (more ACs never lowers usage). For a home with history, a correction factor (actual ÷ predicted) is applied.

The algorithm was chosen on Jul to Dec 2025 against ridge regression, random forest and squared-error boosting, then tested on 2026:

| 2026 test | Daily R² | Median monthly error | Average monthly error |
|---|---|---|---|
| Baseline: same month last year | 0.871 | 5.5% | 24 units |
| Model, given the actual weather | 0.959 | 2.6% | 10 units |
| **Forecast**, typical weather + home's history | 0.896 | 5.0% | 18 units |
| **Forecast**, never-seen home, profile only | 0.813 | 12.5% | 36 units |

The "Forecast" rows are the ones to judge real use by, because future weather is not known. The first three rows are for all 200 homes; the last is for 40 homes held out of training.

**Fault detection:** each day is compared with what the model expects for that home. On 2026 data: precision 0.88, recall 0.86, and 86 of 90 injected fault periods noticed.

## Rebuild and test

```bash
python generate_data.py       # rebuild the dataset (under a minute)
python train_model.py         # retrain and re-evaluate (about 5 minutes on 2 cores)
python tests/test_tariff.py   # bill engine tests
```

## Tariff

Rates live in `config/tariff.json`: S.R.O. 279(I)/2026 slabs and fixed charges, surcharges, the quarterly and fuel adjustments for Dec 2026 to Feb 2027 bills, electricity duty, GST and non-filer income tax. The sidebar lets you change the adjustments, duty and filer status.

**Annual rebasing is due from January 2027.** Update the file when the new rates are notified.

## Limitations

- Simulated homes make the scores optimistic. Real households are noisier.
- Bills are estimates. Arrears, meter rent, reading-date differences and local charges are not included.
- Time-of-use billing (5 kW and above) is not modelled.
- Savings figures are engineering estimates, and equipment costs are not included.
- 2027 Ramadan and Eid dates are approximate.
- Retraining on real data needs changes: real meters usually lack the appliance split and fault labels that `train_model.py` expects.

## Layout

```
app.py               Streamlit entry point
views/               one file per page
src/                 tariff engine, features, forecasting, fault detection, savings
generate_data.py     dataset generator
train_model.py       training and evaluation
models/              trained model, metrics, test predictions
config/tariff.json   current rates
tests/               bill engine tests
```
