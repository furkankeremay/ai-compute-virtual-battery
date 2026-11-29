import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

# 1. LOAD DATA
solar_df = pd.read_csv("data/solar_ankara.csv", comment="#")
solar_cf = solar_df["electricity"].values[:8760]
solar_cf = np.roll(solar_cf, 3)  # Align UTC to Turkey local time (UTC+3)

# EPİAŞ PTF data (if you downloaded the Excel file, use pd.read_excel("data/ptf_2025.xlsx"))
ptf_df = pd.read_csv("data/ptf_2025.csv", sep=";", decimal=",")

usd_col = [c for c in ptf_df.columns if "USD" in c.upper()][0]
ptf_usd = pd.to_numeric(
    ptf_df[usd_col].astype(str).str.replace(",", "."), errors="coerce"
).dropna().values[:8760]

T = min(len(solar_cf), len(ptf_usd))
DAYS = T // 24
T = DAYS * 24  # Trim to a whole number of days
solar_cf = solar_cf[:T]
ptf_usd = ptf_usd[:T]

# 2. ANNUALIZED COSTS ($ per MW or MWh per year)
COST_SOLAR_MW = 101_000      # $/MW-year
COST_BATT_MWH = 33_500       # $/MWh-year
COST_BATT_MW  = 22_000       # $/MW-year
ETA = 0.92                   # Charge/discharge efficiency
AVG_LOAD_MW = 8.0            # Average 8 MW -> 192 MWh per day

def run_scenario(flex, max_grid_share=1.0):
    # Variable indices (5*T + 3 variables in total):
    # [0..T-1]: grid_buy, [T..2T-1]: ch, [2T..3T-1]: dis, [3T..4T-1]: soc, [4T..5T-1]: load
    # 5T: cap_solar, 5T+1: cap_batt_e, 5T+2: cap_batt_p
    N = 5 * T + 3
    idx_g, idx_c, idx_d, idx_s, idx_l = 0, T, 2 * T, 3 * T, 4 * T
    idx_solar, idx_be, idx_bp = 5 * T, 5 * T + 1, 5 * T + 2

    # Objective function (minimize)
    c = np.zeros(N)
    c[idx_g:idx_g + T] = ptf_usd
    c[idx_solar] = COST_SOLAR_MW
    c[idx_be] = COST_BATT_MWH
    c[idx_bp] = COST_BATT_MW

    # Variable bounds
    l_min = AVG_LOAD_MW * (1 - flex)
    l_max = AVG_LOAD_MW * (1 + flex)
    bounds = [(0, None)] * (4 * T) + [(l_min, l_max)] * T + [(0, None)] * 3

    # Inequality constraints (A_ub @ x <= b_ub) -> 4*T + 1 rows
    A_ub = lil_matrix((4 * T + 1, N))
    b_ub = np.zeros(4 * T + 1)

    for t in range(T):
        # 1) Energy balance: load + ch - grid - dis - solar_cf * cap_solar <= 0
        A_ub[t, idx_l + t] = 1.0
        A_ub[t, idx_c + t] = 1.0
        A_ub[t, idx_g + t] = -1.0
        A_ub[t, idx_d + t] = -1.0
        A_ub[t, idx_solar] = -solar_cf[t]

        # 2) Charge <= cap_batt_p
        A_ub[T + t, idx_c + t] = 1.0
        A_ub[T + t, idx_bp] = -1.0

        # 3) Discharge <= cap_batt_p
        A_ub[2 * T + t, idx_d + t] = 1.0
        A_ub[2 * T + t, idx_bp] = -1.0

        # 4) SoC <= cap_batt_e
        A_ub[3 * T + t, idx_s + t] = 1.0
        A_ub[3 * T + t, idx_be] = -1.0

    # 5) Grid share limit: sum(grid_buy) <= max_grid_share * total_load
    A_ub[4 * T, idx_g:idx_g + T] = 1.0
    b_ub[4 * T] = max_grid_share * AVG_LOAD_MW * T

    # Equality constraints (A_eq @ x == b_eq) -> T + DAYS rows
    A_eq = lil_matrix((T + DAYS, N))
    b_eq = np.zeros(T + DAYS)

    for t in range(T):
        # 6) SoC dynamics: soc[t] - soc[t-1] - ETA*ch[t] + (1/ETA)*dis[t] == 0
        A_eq[t, idx_s + t] = 1.0
        if t > 0:
            A_eq[t, idx_s + t - 1] = -1.0
        A_eq[t, idx_c + t] = -ETA
        A_eq[t, idx_d + t] = 1.0 / ETA

    for d in range(DAYS):
        # 7) Daily compute target: sum(load) == AVG_LOAD_MW * 24
        for h in range(24):
            A_eq[T + d, idx_l + 24 * d + h] = 1.0
        b_eq[T + d] = AVG_LOAD_MW * 24

    res = linprog(
        c,
        A_ub=A_ub.tocsc(), b_ub=b_ub,
        A_eq=A_eq.tocsc(), b_eq=b_eq,
        bounds=bounds,
        method="highs"
    )

    if not res.success:
        raise RuntimeError(f"Solve failed: {res.message}")

    x = res.x
    grid_cost = np.dot(ptf_usd, x[idx_g:idx_g + T])
    return {
        "Flex (%)": int(flex * 100),
        "Total Cost ($M/yr)": round(res.fun / 1e6, 3),
        "Solar (MW)": round(x[idx_solar], 2),
        "Batt (MWh)": round(x[idx_be], 2),
        "Grid Spend ($M/yr)": round(grid_cost / 1e6, 3),
    }

print("=== CASE 1: GRID-CONNECTED (WHOLESALE PTF) ===")
print(pd.DataFrame([run_scenario(f, max_grid_share=1.0) for f in [0.0, 0.25, 0.50, 0.75, 1.0]]).to_string(index=False))

print("\n=== CASE 2: 90% RENEWABLE MANDATE (GREEN DATA CENTER) ===")
print(pd.DataFrame([run_scenario(f, max_grid_share=0.10) for f in [0.0, 0.25, 0.50, 0.75, 1.0]]).to_string(index=False))