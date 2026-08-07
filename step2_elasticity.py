"""
Step 2 - Price Elasticity Estimation
log(units) ~ log(price) + promotion + seasonality (Fourier terms) + trend,
estimated per SKU. Reports elasticity with 95% CI, flags elastic/inelastic.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import json

df = pd.read_csv("/home/claude/mmm_project/price_elasticity_synthetic.csv", parse_dates=["week"])
df["week_idx"] = df.groupby("sku").cumcount()
df["log_units"] = np.log(df["units_sold"])
df["log_price"] = np.log(df["price"])
df["sin52"] = np.sin(2 * np.pi * df["week_idx"] / 52)
df["cos52"] = np.cos(2 * np.pi * df["week_idx"] / 52)

results = {}
rows_out = []

for sku, g in df.groupby("sku"):
    X = g[["log_price", "promotion_flag", "sin52", "cos52", "week_idx"]].copy()
    X = sm.add_constant(X)
    y = g["log_units"]
    model = sm.OLS(y, X).fit(cov_type="HC1")  # robust SEs

    elasticity = model.params["log_price"]
    ci_low, ci_high = model.conf_int().loc["log_price"]
    pval = model.pvalues["log_price"]

    category = g["category"].iloc[0]
    flag = "ELASTIC (|e|>1: price cut grows revenue)" if elasticity < -1 else "INELASTIC (|e|<1: price cut shrinks revenue)"

    results[sku] = {
        "category": category,
        "elasticity": float(elasticity),
        "ci_95": [float(ci_low), float(ci_high)],
        "p_value": float(pval),
        "r_squared": float(model.rsquared),
        "promo_lift_log": float(model.params["promotion_flag"]),
        "current_avg_price": float(g["price"].tail(8).mean()),
        "current_avg_units": float(g["units_sold"].tail(8).mean()),
        "flag": flag,
    }
    rows_out.append({
        "sku": sku, "category": category, "elasticity": elasticity,
        "ci_low": ci_low, "ci_high": ci_high, "p_value": pval,
        "current_avg_price": g["price"].tail(8).mean(),
        "current_avg_units": g["units_sold"].tail(8).mean(),
        "flag": flag,
    })

summary_df = pd.DataFrame(rows_out).sort_values("elasticity")
print(summary_df.to_string(index=False))

with open("/home/claude/mmm_project/step2_results.json", "w") as f:
    json.dump(results, f, indent=2)

summary_df.to_csv("/home/claude/mmm_project/step2_elasticity_summary.csv", index=False)
