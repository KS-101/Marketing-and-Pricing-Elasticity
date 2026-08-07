"""
Synthetic data generation for the Marketing Mix & Pricing Elasticity project.

NOTE ON DATA PROVENANCE:
Kaggle is not reachable from this sandboxed environment (network egress is
restricted to package registries only), so per the project brief's own
fallback clause, both datasets below are SYNTHETIC but constructed to mimic
realistic, well-documented patterns from real marketing-mix and retail
pricing studies:
  - Marketing mix: adstock decay rates, diminishing-returns saturation curves,
    and TV/Radio/Social spend ratios are calibrated to typical ranges reported
    in MMM literature (e.g., Google/Meta MMM whitepapers, Robyn/PyMC-Marketing
    example datasets).
  - Pricing: per-SKU elasticities are drawn to span the realistic range seen
    in grocery/e-commerce scanner data (staples: -0.3 to -0.9 inelastic;
    discretionary/branded: -1.2 to -2.5 elastic), with promotion and
    seasonality effects layered on top, mirroring public retail scanner data.

Every synthetic figure is documented inline. This script is idempotent —
rerunning it regenerates the same data (seeded).
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

# ---------------------------------------------------------------------------
# 1. MARKETING MIX DATA (weekly, 2 years = 104 weeks)
# ---------------------------------------------------------------------------
n_weeks = 104
weeks = pd.date_range("2024-01-01", periods=n_weeks, freq="W-MON")

# Base spend levels (weekly $), with some week-to-week variation + occasional
# campaign bursts, so there is enough independent variation to identify
# separate channel effects (avoids collinearity that would make ROI
# unidentifiable).
def spend_series(base, noise_sd, burst_weeks, burst_mult, trend=0.0):
    s = base + rng.normal(0, noise_sd, n_weeks)
    s = np.clip(s, base * 0.2, None)
    s = s * (1 + trend * np.arange(n_weeks) / n_weeks)
    for w in burst_weeks:
        s[w] *= burst_mult
    return np.clip(s, 0, None)

tv_spend = spend_series(base=18000, noise_sd=4000,
                         burst_weeks=rng.choice(n_weeks, 8, replace=False),
                         burst_mult=1.8, trend=0.05)
radio_spend = spend_series(base=6000, noise_sd=2000,
                            burst_weeks=rng.choice(n_weeks, 6, replace=False),
                            burst_mult=1.6, trend=-0.10)
social_spend = spend_series(base=9000, noise_sd=3000,
                             burst_weeks=rng.choice(n_weeks, 10, replace=False),
                             burst_mult=2.0, trend=0.35)

def adstock(x, decay):
    """Geometric adstock: this week's effective spend = spend + decay * last
    week's effective spend. decay in [0,1) is the carryover rate."""
    out = np.zeros_like(x, dtype=float)
    out[0] = x[0]
    for t in range(1, len(x)):
        out[t] = x[t] + decay * out[t - 1]
    return out

# True (unknown-to-the-analyst) decay rates and diminishing-returns exponents
TRUE_DECAY = {"tv": 0.55, "radio": 0.35, "social": 0.20}
TRUE_SATURATION_EXP = {"tv": 0.62, "radio": 0.70, "social": 0.55}  # <1 => diminishing returns
TRUE_CHANNEL_SCALE = {"tv": 18.0, "radio": 15.0, "social": 24.0}   # $ sales per unit of saturated adstock

tv_ad = adstock(tv_spend, TRUE_DECAY["tv"])
radio_ad = adstock(radio_spend, TRUE_DECAY["radio"])
social_ad = adstock(social_spend, TRUE_DECAY["social"])

def saturate(x, exp):
    return np.power(np.clip(x, 1, None), exp)

tv_effect = TRUE_CHANNEL_SCALE["tv"] * saturate(tv_ad, TRUE_SATURATION_EXP["tv"])
radio_effect = TRUE_CHANNEL_SCALE["radio"] * saturate(radio_ad, TRUE_SATURATION_EXP["radio"])
social_effect = TRUE_CHANNEL_SCALE["social"] * saturate(social_ad, TRUE_SATURATION_EXP["social"])

base_sales = 30000
trend_sales = np.linspace(0, 4000, n_weeks)
seasonality = 2500 * np.sin(2 * np.pi * np.arange(n_weeks) / 52 + 0.4)
noise = rng.normal(0, 1500, n_weeks)

sales = base_sales + trend_sales + seasonality + tv_effect + radio_effect + social_effect + noise
sales = np.clip(sales, 0, None)

mmm_df = pd.DataFrame({
    "week": weeks,
    "tv_spend": tv_spend.round(2),
    "radio_spend": radio_spend.round(2),
    "social_spend": social_spend.round(2),
    "sales": sales.round(2),
})
mmm_df.to_csv("/home/claude/mmm_project/marketing_mix_synthetic.csv", index=False)

# ---------------------------------------------------------------------------
# 2. PRICE / ELASTICITY DATA (weekly, 6 SKUs across 3 categories, 104 weeks)
# ---------------------------------------------------------------------------
skus = [
    {"sku": "SKU_MILK_1L",       "category": "Staple",       "true_elasticity": -0.35, "base_price": 1.20, "base_units": 4200},
    {"sku": "SKU_BREAD_LOAF",    "category": "Staple",       "true_elasticity": -0.55, "base_price": 2.10, "base_units": 3100},
    {"sku": "SKU_RICE_5KG",      "category": "Staple",       "true_elasticity": -0.70, "base_price": 6.50, "base_units": 1400},
    {"sku": "SKU_SODA_2L",       "category": "Discretionary","true_elasticity": -1.45, "base_price": 1.80, "base_units": 2600},
    {"sku": "SKU_ICECREAM_TUB",  "category": "Discretionary","true_elasticity": -1.90, "base_price": 4.50, "base_units": 1100},
    {"sku": "SKU_PREMIUM_COFFEE","category": "Branded",      "true_elasticity": -2.30, "base_price": 8.90, "base_units": 650},
]

rows = []
for meta in skus:
    price_noise = rng.normal(0, 0.05, n_weeks)          # ~5% week-to-week price variation
    price_cycle = 0.08 * np.sin(2 * np.pi * np.arange(n_weeks) / 26)  # periodic price changes
    log_price_dev = price_noise + price_cycle           # deviation from base price, in log terms
    price = meta["base_price"] * np.exp(log_price_dev)

    promo = (rng.random(n_weeks) < 0.15).astype(float)   # ~15% of weeks on promotion
    promo_price_cut = np.where(promo == 1, 0.15, 0.0)    # promo weeks get an extra 15% price cut
    price = price * (1 - promo_price_cut)

    season = 0.10 * np.sin(2 * np.pi * np.arange(n_weeks) / 52 + rng.uniform(0, 2 * np.pi))
    trend = rng.uniform(-0.15, 0.15) * np.arange(n_weeks) / n_weeks

    log_units = (np.log(meta["base_units"])
                 + meta["true_elasticity"] * np.log(price / meta["base_price"])
                 + 0.35 * promo  # promo lift beyond the price-cut effect (display/feature effect)
                 + season + trend
                 + rng.normal(0, 0.08, n_weeks))
    units = np.exp(log_units)

    for w in range(n_weeks):
        rows.append({
            "week": weeks[w],
            "sku": meta["sku"],
            "category": meta["category"],
            "price": round(price[w], 2),
            "units_sold": round(units[w], 1),
            "promotion_flag": int(promo[w]),
        })

price_df = pd.DataFrame(rows)
price_df.to_csv("/home/claude/mmm_project/price_elasticity_synthetic.csv", index=False)

print("Marketing mix data:", mmm_df.shape)
print(mmm_df.head(3).to_string())
print("\nPrice elasticity data:", price_df.shape)
print(price_df.head(3).to_string())
