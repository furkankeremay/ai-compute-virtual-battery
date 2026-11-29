# Flexible AI Compute as a Virtual Battery (Ankara)

A linear program (LP) that asks: if an AI data center can shift its compute across the day, how much physical battery and solar capacity does it need?

The model sizes an 8 MW (average) data center in Ankara, Turkey, using hourly solar capacity factors and 2025 Turkish wholesale prices (PTF). The data center must complete a fixed amount of compute per day (192 MWh), but a flexibility parameter lets the hourly load vary within ±flex of the average, so compute can follow the sun.

## Model

**Decision variables (hourly, 8,760 steps):** grid purchases, battery charge, battery discharge, battery state of charge (SoC), and compute load. **Sizing variables:** solar capacity (MW), battery energy (MWh), and battery power (MW).

**Objective:** minimize total annualized cost = grid spend (PTF in USD) + solar + battery energy + battery power.

**Constraints:**
- Energy balance each hour: load + charge ≤ grid + discharge + solar generation
- Battery power and energy caps on charge, discharge and SoC
- SoC dynamics with one-way efficiency η = 0.92 (~85% round-trip) applied to charging and discharging
- Daily compute target: Σ load over each day = 8 MW × 24 h
- Hourly load bounded by `[8·(1−flex), 8·(1+flex)]` MW
- Cap on the share of energy bought from the grid

**Scenarios** (flexibility 0%, 25%, 50%, 75%, 100%):
1. **Case 1:** grid-connected, unrestricted grid purchases
2. **Case 2:** 90% renewable mandate (grid ≤ 10% of load)

Solved with SciPy's HiGHS (`scipy.optimize.linprog`).

## Data

Place both files in `data/`.

### Solar: Renewables.ninja
1. Go to [renewables.ninja](https://www.renewables.ninja/) and choose a location in Ankara (39.8651 N, 32.7475 E).
2. Select PV (MERRA-2), year 2019 (10% system loss, 35° tilt, 180° azimuth), and download the hourly CSV as `data/solar_ankara.csv`.
3. The file needs an `electricity` column (capacity factor). Header comment lines starting with `#` are skipped.

### Prices: EPİAŞ PTF
1. Open the [EPİAŞ Transparency Platform](https://seffaflik.epias.com.tr/) and go to Electricity Markets, Day-Ahead Market, Market Clearing Price (PTF).
2. Download the 2025 hourly data as CSV and save it as `data/ptf_2025.csv`. The model expects `;` as separator and `,` as decimal mark, and a column whose name contains `USD`. If you download Excel instead, switch to `pd.read_excel` in `model.py`.

> [!NOTE]
> **Time alignment (UTC+3):** Renewables.ninja timestamps are in UTC, while EPİAŞ prices are in Turkey local time (UTC+3). The code shifts the solar series forward by 3 hours with `np.roll(solar_cf, 3)` so both series share the same clock. If your downloads use different time zones, adjust this shift.

## Setup and Usage

```bash
pip install -r requirements.txt

python model.py        # prints the Case 1 and Case 2 result tables
python make_charts.py  # solves Case 2 and writes charts/*.png
```

`model.py` prints, for each flexibility level, total cost, solar capacity, battery size and grid spend. `make_charts.py` is standalone: it re-implements the same LP in vectorized form and saves the charts below.

## Results

Case 2 (90% renewable mandate): battery size and total cost versus compute flexibility.

![Flexibility vs. battery size and cost](charts/flex_vs_battery_cost.png)

A 48-hour dispatch sample at 100% flexibility: compute ramps up with solar and pauses after sunset, while the battery does less work.

![48-hour dispatch sample](charts/sample_48h_dispatch.png)

## Project Structure

```
model.py          LP scenarios (Case 1 and Case 2)
make_charts.py    Chart generation
data/             Input CSVs (solar_ankara.csv, ptf_2025.csv)
charts/           Output figures
```
