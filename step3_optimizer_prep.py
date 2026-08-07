"""
Compute (a) the marginal-ROI-equalizing optimal budget split across channels
for a fixed total budget, and (b) a price recommendation per SKU, using the
fitted models from steps 1-2. These become the "Recommended" scenario baked
into the Excel tool, which the user can then perturb live.
"""
import json
import numpy as np
from scipy.optimize import minimize

with open("/home/claude/mmm_project/step1_results.json") as f:
    mmm = json.load(f)

with open("/home/claude/mmm_project/step2_results.json") as f:
    elastic = json.load(f)

channels = list(mmm["channel_results"].keys())
cr = mmm["channel_results"]
total_budget = mmm["total_current_weekly_spend"]

def response(S, ch):
    r = cr[ch]
    return r["coefficient"] * np.power(np.clip(S, 1, None) / (1 - r["decay"]), r["saturation_exponent"])

def neg_total_sales(x):
    return -sum(response(x[i], ch) for i, ch in enumerate(channels))

x0 = np.array([cr[ch]["current_weekly_spend"] for ch in channels])
cons = {"type": "eq", "fun": lambda x: x.sum() - total_budget}

# Unconstrained optimum (diagnostic only): with only 104 weeks of data, the
# saturation curve is poorly pinned down near very low spend, so an
# unconstrained solver can chase a corner solution (e.g. cutting a channel
# to near-zero) that overstates confidence in the curve's low-spend region.
bounds_unconstrained = [(500, total_budget - 1000) for _ in channels]
opt_uncon = minimize(neg_total_sales, x0, bounds=bounds_unconstrained,
                      constraints=[cons], method="SLSQP")
optimal_split_unconstrained = dict(zip(channels, opt_uncon.x))

# Constrained (recommended) optimum: standard test-and-learn guardrail --
# cap any single reallocation round at a maximum +/-40% move per channel,
# so the recommendation is an actionable first step rather than a full bet
# on a noisily-estimated curve extreme.
MAX_MOVE_PCT = 0.40
bounds = [
    (cr[ch]["current_weekly_spend"] * (1 - MAX_MOVE_PCT),
     cr[ch]["current_weekly_spend"] * (1 + MAX_MOVE_PCT))
    for ch in channels
]
opt = minimize(neg_total_sales, x0, bounds=bounds, constraints=[cons], method="SLSQP")
optimal_split = dict(zip(channels, opt.x))

print("=== Optimal budget split (fixed total budget, capped at +/-40% per channel) ===")
for ch in channels:
    print(f"{ch}: current=${cr[ch]['current_weekly_spend']:.0f} -> recommended=${optimal_split[ch]:.0f} "
          f"(unconstrained optimum: ${optimal_split_unconstrained[ch]:.0f})")

current_total_sales = sum(response(cr[ch]["current_weekly_spend"], ch) for ch in channels)
optimal_total_sales = sum(response(optimal_split[ch], ch) for ch in channels)
print(f"Projected weekly sales lift from reallocation: ${optimal_total_sales - current_total_sales:.0f} "
      f"({(optimal_total_sales/current_total_sales - 1)*100:.2f}%)")

# --- Sensitivity: recompute optimal split if each channel's coefficient
# (marginal ROI driver) is off by -20%,-10%,+10%,+20% -- applied uniformly
# across all channels at once (a common-shock scenario, e.g. "our overall
# MMM model overstates/understates ROI") ---
sensitivity_rows = []
for pct in [-0.20, -0.10, 0.0, 0.10, 0.20]:
    def resp_shift(S, ch, pct=pct):
        r = cr[ch]
        coef = r["coefficient"] * (1 + pct)
        return coef * np.power(np.clip(S, 1, None) / (1 - r["decay"]), r["saturation_exponent"])
    def neg_sales_shift(x, pct=pct):
        return -sum(resp_shift(x[i], ch, pct) for i, ch in enumerate(channels))
    o = minimize(neg_sales_shift, x0, bounds=bounds, constraints=[cons], method="SLSQP")  # capped bounds
    split = dict(zip(channels, o.x))
    sensitivity_rows.append({"pct_shock": pct, **{f"{ch}_recommended": split[ch] for ch in channels}})

print("\n=== Sensitivity of recommended split to uniform ROI shock ===")
for row in sensitivity_rows:
    print(row)

# --- Price recommendation per SKU ---
# Elastic (e <= -1): recommend a price DECREASE. Cap the test cut at 10%
# (a standard "test discount" guardrail; margin/cost data isn't available so
# we don't push to the theoretical unconstrained optimum, which would be a
# corner solution at very low prices).
# Inelastic (-1 < e < 0): recommend a price INCREASE up to a MINIMUM VOLUME
# FLOOR (95% of current volume is used as the floor -- a typical guardrail
# so a price rise doesn't erode too much unit volume / shelf presence).
VOLUME_FLOOR_RATIO = 0.95
DISCOUNT_TEST_CUT = 0.10

price_recs = {}
for sku, r in elastic.items():
    e = r["elasticity"]
    p0 = r["current_avg_price"]
    q0 = r["current_avg_units"]
    if e <= -1:
        new_price = p0 * (1 - DISCOUNT_TEST_CUT)
        rationale = "elastic: test price cut, volume gain outweighs price cut"
    else:
        new_price = p0 * (VOLUME_FLOOR_RATIO ** (1 / e))
        rationale = "inelastic: raise price to the point volume hits floor"
    new_units = q0 * (new_price / p0) ** e
    price_recs[sku] = {
        "elasticity": e, "current_price": p0, "current_units": q0,
        "recommended_price": new_price, "recommended_units": new_units,
        "current_revenue": p0 * q0, "recommended_revenue": new_price * new_units,
        "rationale": rationale,
    }

print("\n=== Price recommendations ===")
for sku, r in price_recs.items():
    print(f"{sku}: e={r['elasticity']:.2f}, P0={r['current_price']:.2f}->P*={r['recommended_price']:.2f}, "
          f"Rev0={r['current_revenue']:.0f}->Rev*={r['recommended_revenue']:.0f} ({r['rationale']})")

out = {
    "total_budget": float(total_budget),
    "optimal_split": {ch: float(v) for ch, v in optimal_split.items()},
    "optimal_split_unconstrained": {ch: float(v) for ch, v in optimal_split_unconstrained.items()},
    "max_move_pct": MAX_MOVE_PCT,
    "current_total_sales": float(current_total_sales),
    "optimal_total_sales": float(optimal_total_sales),
    "sensitivity_rows": sensitivity_rows,
    "price_recommendations": price_recs,
    "volume_floor_ratio": VOLUME_FLOOR_RATIO,
    "discount_test_cut": DISCOUNT_TEST_CUT,
}
with open("/home/claude/mmm_project/step3_optimizer_results.json", "w") as f:
    json.dump(out, f, indent=2)
