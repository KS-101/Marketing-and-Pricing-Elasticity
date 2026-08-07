"""
Step 1 - Marketing Mix / Channel ROI
Fit sales ~ adstocked spend per channel, compute marginal ROI at current
spend, flag under/over-invested channels.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import json

df = pd.read_csv("/home/claude/mmm_project/marketing_mix_synthetic.csv", parse_dates=["week"])

def adstock(x, decay):
    out = np.zeros_like(x, dtype=float)
    out[0] = x[0]
    for t in range(1, len(x)):
        out[t] = x[t] + decay * out[t - 1]
    return out

channels = ["tv_spend", "radio_spend", "social_spend"]

# --- Grid-search adstock decay per channel (simple, transparent approach:
# pick decay that maximizes overall model R^2, a standard lightweight MMM
# practice when a Bayesian/nonlinear-least-squares fit is out of scope). ---
decay_grid = np.arange(0.0, 0.85, 0.05)

def build_design(decays):
    X = pd.DataFrame({"week_idx": np.arange(len(df))})
    for ch, d in zip(channels, decays):
        X[ch + "_ad"] = adstock(df[ch].values, d)
    return X

best_r2 = -np.inf
best_decays = None
for d_tv in decay_grid:
    for d_radio in decay_grid:
        for d_social in decay_grid:
            X = build_design([d_tv, d_radio, d_social])
            Xc = sm.add_constant(X)
            model = sm.OLS(df["sales"], Xc).fit()
            if model.rsquared > best_r2:
                best_r2 = model.rsquared
                best_decays = (d_tv, d_radio, d_social)

print("Best decay rates (tv, radio, social):", best_decays, "R^2:", round(best_r2, 4))

X = build_design(best_decays)
Xc = sm.add_constant(X)
linear_stage_model = sm.OLS(df["sales"], Xc).fit()
print(linear_stage_model.summary())

# --- Stage 2: given the decay rates above, grid-search a saturation exponent
# per channel (adstock^exponent) to capture diminishing returns. Exponent=1
# recovers the plain linear-in-adstock model; exponent<1 bends the response
# curve so marginal ROI declines with spend, which is what makes the Excel
# reallocation optimization meaningful (a linear ROI model has no interior
# optimum -- it would push 100% of budget into the single highest-ROI
# channel, which is not a realistic recommendation). This mirrors how real
# MMM tools (Robyn, LightweightMMM) apply a Hill/power saturation transform
# on top of adstock. ---
exp_grid = np.array([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

def build_design_sat(decays, exps):
    Xd = pd.DataFrame({"week_idx": np.arange(len(df))})
    for ch, d, e in zip(channels, decays, exps):
        ad = adstock(df[ch].values, d)
        Xd[ch + "_ad_sat"] = np.power(np.clip(ad, 1, None), e)
    return Xd

best_r2_sat = -np.inf
best_exps = None
for e_tv in exp_grid:
    for e_radio in exp_grid:
        for e_social in exp_grid:
            Xd = build_design_sat(best_decays, [e_tv, e_radio, e_social])
            Xdc = sm.add_constant(Xd)
            m = sm.OLS(df["sales"], Xdc).fit()
            if m.rsquared > best_r2_sat:
                best_r2_sat = m.rsquared
                best_exps = (e_tv, e_radio, e_social)

print("\nBest saturation exponents (tv, radio, social):", best_exps, "R^2:", round(best_r2_sat, 4))
Xd = build_design_sat(best_decays, best_exps)
Xdc = sm.add_constant(Xd)
final_model = sm.OLS(df["sales"], Xdc).fit()
print(final_model.summary())

recent_spend = {ch: df[ch].tail(8).mean() for ch in channels}

def response_curve(S, coef, decay, exp):
    return coef * np.power(np.clip(S, 1, None) / (1 - decay), exp)

def marginal_roi_fn(S, coef, decay, exp):
    return coef * exp * np.power(np.clip(S, 1, None), exp - 1) / np.power(1 - decay, exp)

results = {}
for ch, decay, exp in zip(channels, best_decays, best_exps):
    coef = final_model.params[ch + "_ad_sat"]
    current_spend = recent_spend[ch]
    marginal_roi = marginal_roi_fn(current_spend, coef, decay, exp)
    current_effect = response_curve(current_spend, coef, decay, exp)
    results[ch] = {
        "decay": float(decay),
        "saturation_exponent": float(exp),
        "coefficient": float(coef),
        "marginal_roi": float(marginal_roi),
        "current_weekly_spend": float(current_spend),
        "current_attributed_sales": float(current_effect),
    }

# Average ROI (attributed sales / spend, at current levels) for reference --
# the reallocation decision itself is driven by comparing marginal ROI
# ACROSS channels (the standard MMM logic: budget is optimally allocated
# when the marginal ROI of the next dollar is equalized across channels; a
# channel whose marginal ROI sits well above the portfolio average is where
# the next dollar should go, and a channel sitting well below it is where
# dollars should come from).
for ch in channels:
    results[ch]["average_roi_at_current_spend"] = float(
        results[ch]["current_attributed_sales"] / recent_spend[ch]
    )

total_spend_now = sum(recent_spend.values())
portfolio_marginal_roi = sum(
    results[ch]["marginal_roi"] * recent_spend[ch] for ch in channels
) / total_spend_now

for ch in channels:
    mr = results[ch]["marginal_roi"]
    results[ch]["portfolio_avg_marginal_roi"] = float(portfolio_marginal_roi)
    results[ch]["under_or_over_invested"] = (
        "UNDER-invested (next $ should go here)" if mr > 1.15 * portfolio_marginal_roi
        else "OVER-invested (reallocate away)" if mr < 0.85 * portfolio_marginal_roi
        else "near-optimal"
    )

with open("/home/claude/mmm_project/step1_results.json", "w") as f:
    json.dump({
        "best_decays": {ch: float(d) for ch, d in zip(channels, best_decays)},
        "best_saturation_exponents": {ch: float(e) for ch, e in zip(channels, best_exps)},
        "model_r2": float(best_r2_sat),
        "model_params": {k: float(v) for k, v in final_model.params.items()},
        "model_conf_int": {k: [float(v[0]), float(v[1])] for k, v in final_model.conf_int().iterrows()},
        "channel_results": results,
        "portfolio_marginal_roi": float(portfolio_marginal_roi),
        "total_current_weekly_spend": float(total_spend_now),
    }, f, indent=2)

print("\n=== Marginal ROI summary ===")
for ch in channels:
    r = results[ch]
    print(f"{ch}: decay={r['decay']:.2f}, marginal_roi=${r['marginal_roi']:.2f}/$, "
          f"avg_roi=${r['average_roi_at_current_spend']:.2f}/$, current_wk_spend=${r['current_weekly_spend']:.0f} "
          f"-> {r['under_or_over_invested']}")
