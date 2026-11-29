"""Generate Substack charts from the Case 2 (90% renewable) LP in model.py.

Standalone: re-implements the same LP (vectorised) and returns full solutions.
Outputs: charts/flex_vs_battery_cost.png, charts/sample_48h_dispatch.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csc_matrix, vstack

# ---------- Data (identical to model.py) ----------
solar_df = pd.read_csv("data/solar_ankara.csv", comment="#")
solar_cf = np.roll(solar_df["electricity"].values[:8760], 3)
ptf_df = pd.read_csv("data/ptf_2025.csv", sep=";", decimal=",")
usd_col = [c for c in ptf_df.columns if "USD" in c.upper()][0]
ptf_usd = pd.to_numeric(
    ptf_df[usd_col].astype(str).str.replace(",", "."), errors="coerce"
).dropna().values[:8760]

T = min(len(solar_cf), len(ptf_usd))
DAYS = T // 24
T = DAYS * 24
solar_cf, ptf_usd = solar_cf[:T], ptf_usd[:T]

COST_SOLAR_MW, COST_BATT_MWH, COST_BATT_MW = 101_000, 33_500, 22_000
ETA, AVG_LOAD_MW = 0.92, 8.0


def solve(flex, max_grid_share=0.10):
    N = 5 * T + 3
    g, ch, di, so, ld = 0, T, 2 * T, 3 * T, 4 * T
    iS, iE, iP = 5 * T, 5 * T + 1, 5 * T + 2
    t = np.arange(T)
    ones = np.ones(T)

    c = np.zeros(N)
    c[g:g + T] = ptf_usd
    c[iS], c[iE], c[iP] = COST_SOLAR_MW, COST_BATT_MWH, COST_BATT_MW
    lo, hi = AVG_LOAD_MW * (1 - flex), AVG_LOAD_MW * (1 + flex)
    bounds = [(0, None)] * (4 * T) + [(lo, hi)] * T + [(0, None)] * 3

    def blk(rows, cols, vals, m):
        return coo_matrix((vals, (rows, cols)), shape=(m, N))

    # Energy balance, charge/discharge/SoC caps, grid share
    r = np.concatenate
    bal = blk(r([t, t, t, t, t]),
              r([ld + t, ch + t, g + t, di + t, np.full(T, iS)]),
              r([ones, ones, -ones, -ones, -solar_cf]), T)
    chc = blk(r([t, t]), r([ch + t, np.full(T, iP)]), r([ones, -ones]), T)
    dic = blk(r([t, t]), r([di + t, np.full(T, iP)]), r([ones, -ones]), T)
    soc = blk(r([t, t]), r([so + t, np.full(T, iE)]), r([ones, -ones]), T)
    grd = blk(np.zeros(T, int), g + t, ones, 1)
    A_ub = csc_matrix(vstack([bal, chc, dic, soc, grd]))
    b_ub = np.zeros(4 * T + 1)
    b_ub[-1] = max_grid_share * AVG_LOAD_MW * T

    # SoC dynamics + daily compute quota
    prev = t[1:]
    dyn = blk(r([t, t, t, prev]),
              r([so + t, ch + t, di + t, so + prev - 1]),
              r([ones, -ETA * ones, ones / ETA, -np.ones(T - 1)]), T)
    day_rows = np.repeat(np.arange(DAYS), 24)
    quota = blk(day_rows, ld + t, ones, DAYS)
    A_eq = csc_matrix(vstack([dyn, quota]))
    b_eq = np.concatenate([np.zeros(T), np.full(DAYS, AVG_LOAD_MW * 24)])

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    x = res.x
    return {
        "flex": flex, "cost": res.fun / 1e6, "batt": x[iE], "solar": x[iS],
        "load": x[ld:ld + T], "ch": x[ch:ch + T], "dis": x[di:di + T],
        "grid": x[g:g + T],
    }


# ---------- Style ----------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 12, "axes.titlesize": 15, "axes.titleweight": "bold",
    "axes.labelsize": 12, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "figure.dpi": 100, "savefig.dpi": 300,
})
BLUE, ORANGE, GREEN, GRAY, RED = "#2b6cb0", "#dd8a1d", "#2f9e6b", "#6b7280", "#c0392b"

os.makedirs("charts", exist_ok=True)
flexes = [0.0, 0.25, 0.50, 0.75, 1.0]
print("Solving Case 2 for 5 flex levels...")
sols = [solve(f) for f in flexes]
for s in sols:
    print(f"  flex {s['flex']:.0%}: cost ${s['cost']:.3f}M, battery {s['batt']:.2f} MWh, solar {s['solar']:.2f} MW")

# ---------- Chart 1 ----------
x = [s["flex"] * 100 for s in sols]
batt = [s["batt"] for s in sols]
cost = [s["cost"] for s in sols]
b_pct = (batt[-1] / batt[0] - 1) * 100
c_pct = (cost[-1] / cost[0] - 1) * 100

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.4))
for ax, y, col, ttl, fmt in [
    (a1, batt, BLUE, "Physical battery size (MWh)", "{:.2f} MWh"),
    (a2, cost, ORANGE, "Total annual cost (\\$M / yr)", "\\${:.3f}M"),
]:
    ax.plot(x, y, "-o", color=col, lw=2.8, ms=8)
    ax.set_ylim(0, max(y) * 1.2)
    ax.set_xlim(-12, 112)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:.0f}%" for v in x])
    ax.set_xlabel("Compute flexibility")
    ax.set_title(ttl, loc="left", pad=12)
    for xi, yi in zip(x, y):
        ax.annotate(fmt.format(yi), (xi, yi), textcoords="offset points",
                    xytext=(0, 12), ha="center", fontsize=10.5, color=col)
    ax.spines["left"].set_color("#bbb")
    ax.spines["bottom"].set_color("#bbb")
    ax.tick_params(colors="#444")
a1.annotate(f"{b_pct:.1f}%", xy=(60, (batt[0] + batt[-1]) / 2 * 0.62), fontsize=22,
            fontweight="bold", color=BLUE, ha="center")
a2.annotate(f"{c_pct:.1f}%", xy=(60, (cost[0] + cost[-1]) / 2 * 0.62), fontsize=22,
            fontweight="bold", color=ORANGE, ha="center")
fig.suptitle("A flexible AI workload shrinks the battery you need to build",
             x=0.01, ha="left", fontsize=17, fontweight="bold")
fig.text(0.01, 0.895, "Case 2: 90% renewable mandate, 8 MW data center, Ankara solar",
         fontsize=12, color=GRAY)
fig.text(0.01, 0.01, "Source: LP model (scipy HiGHS), Renewables.ninja Ankara solar, "
         "EPİAŞ 2025 PTF, NREL ATB costs", fontsize=9, color=GRAY)
fig.tight_layout(rect=(0, 0.03, 1, 0.88))
fig.savefig("charts/flex_vs_battery_cost.png", facecolor="white")
plt.close(fig)

# ---------- Chart 2 ----------
s = sols[-1]
solar_mw = s["solar"] * solar_cf
day_sum = solar_mw.reshape(DAYS, 24).sum(axis=1)
# Summer = Jun 1 (day 151) to Aug 31 (day 242); pick sunniest consecutive pair
cands = range(151, 242)
d0 = max(cands, key=lambda d: day_sum[d] + day_sum[d + 1])
sl = slice(d0 * 24, d0 * 24 + 48)
hrs = np.arange(48)
date0 = pd.Timestamp("2025-01-01") + pd.Timedelta(days=d0)
print(f"48h window: day {d0} ({date0:%b %d} to {date0 + pd.Timedelta(days=1):%b %d})")

sol, load = solar_mw[sl], s["load"][sl]
ch, dis = s["ch"][sl], s["dis"][sl]

fig, (top, bot) = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                               gridspec_kw={"height_ratios": [2, 1.1], "hspace": 0.12})
top.fill_between(hrs, sol, color="#f6c85f", alpha=0.55, lw=0)
top.plot(hrs, sol, color=ORANGE, lw=2, label="Solar generation")
top.step(hrs, load, where="mid", color=BLUE, lw=2.8, label="Flexible AI load")
top.axhline(AVG_LOAD_MW, color=GRAY, lw=1.2, ls="--")
top.text(36, AVG_LOAD_MW + 0.6, "Rigid 8 MW baseline", ha="center", color=GRAY, fontsize=10.5)
top.set_ylabel("Power (MW)")
top.set_title("The AI workload acts as a virtual battery", loc="left", pad=26)
top.text(0, 1.03, f"Case 2, 100% flex, sunny summer days ({date0:%b %d}–{date0 + pd.Timedelta(days=1):%b %d}), 8 MW avg. load",
         transform=top.transAxes, color=GRAY, fontsize=11.5)
top.set_ylim(-1, 46)
top.legend(frameon=False, loc="upper right", ncol=1, bbox_to_anchor=(1, 1.0))

pk = int(np.argmax(load[:24]))
top.annotate("Ramps up as\nsolar peaks", xy=(pk, load[pk]),
             xytext=(12.5, 26), ha="center", va="center", fontsize=10.5, color=BLUE,
             arrowprops=dict(arrowstyle="->", color=BLUE))
ni = int(np.argmin(load[12:24 + 6])) + 12
top.annotate("Compute pauses\nafter sunset", xy=(ni + 24 if load[ni] > load[ni + 24] else ni, 0),
             xytext=(ni + 3, 20), fontsize=10.5, color=BLUE,
             arrowprops=dict(arrowstyle="->", color=BLUE))

bot.bar(hrs, -ch, color=GREEN, alpha=0.45, width=0.85, label="Battery charging")
bot.bar(hrs, dis, color=RED, alpha=0.6, width=0.85, label="Battery discharging")
bot.axhline(0, color="#444", lw=0.8)
bot.set_ylabel("Battery power (MW)")
bot.set_ylim(-15, 19)
bot.legend(frameon=False, loc="upper left", ncol=2)
bot.set_xticks(range(0, 49, 6))
bot.set_xticklabels([f"{h % 24:02d}:00" for h in range(0, 49, 6)])
bot.set_xlabel("Hour of day (local time, Turkey)")

for ax in (top, bot):
    ax.spines["left"].set_color("#bbb")
    ax.spines["bottom"].set_color("#bbb")
    ax.set_xlim(-0.5, 47.5)
fig.text(0.01, 0.005, "Source: LP model, Case 2 (90% renewable) at 100% flexibility", fontsize=9, color=GRAY)
fig.savefig("charts/sample_48h_dispatch.png", facecolor="white", bbox_inches="tight")
plt.close(fig)
print("Saved charts/flex_vs_battery_cost.png and charts/sample_48h_dispatch.png")
