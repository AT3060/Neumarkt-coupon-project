import os
import pandas as pd

GOLD, OUT = "data/gold", "demo/results"
os.makedirs(OUT, exist_ok=True)

NAMES = {2: "Loyal Core", 3: "Frequent Top-up", 0: "Stock-up Bargain Hunters", 1: "Lapsing"}
ORDER = ["Loyal Core", "Frequent Top-up", "Stock-up Bargain Hunters", "Lapsing"]

# --- 1) Segment profiles with readable names ---
p = pd.read_csv(f"{GOLD}/segment_profiles.csv")
p["Segment"] = p["cluster"].map(NAMES)
revenue = p["households"] * p["total_spend"]
p["Household share"] = p["households"] / p["households"].sum()
p["Revenue share"] = revenue / revenue.sum()
seg = (p[["Segment", "households", "Household share", "Revenue share", "n_baskets",
          "avg_days_between_trips", "avg_basket_value", "total_spend", "recency_days",
          "share_items_on_promo", "private_label_share", "n_coupon_uses",
          "n_campaigns_received", "n_redemptions"]]
       .rename(columns={"households": "Households", "n_baskets": "Trips (2 yrs)",
                        "avg_days_between_trips": "Days between trips",
                        "avg_basket_value": "Avg. basket ($)", "total_spend": "Spend 2 yrs ($)",
                        "recency_days": "Days since last visit",
                        "share_items_on_promo": "Items bought on promo",
                        "private_label_share": "Private label share",
                        "n_coupon_uses": "Coupon uses", "n_campaigns_received": "Campaigns received",
                        "n_redemptions": "Coupons redeemed"})
       .set_index("Segment").loc[ORDER].reset_index().round(2))
seg.to_csv(f"{OUT}/segments.csv", index=False)

# --- 2) Campaign impact and model results (already aggregated) ---
pd.read_csv(f"{GOLD}/campaign_impact.csv").to_csv(f"{OUT}/campaign_impact.csv", index=False)
pd.read_csv(f"{GOLD}/redemption_model_results.csv").to_csv(f"{OUT}/model_results.csv", index=False)

# --- 3) Coefficients with readable feature names ---
READABLE = {"n_coupon_uses_pre": "Past coupon uses", "recency_pre": "Days since last visit",
            "n_redemptions_pre": "Past campaign redemptions", "camp_n_coupons": "Coupons in campaign",
            "spend_last_8w": "Spend in last 8 weeks", "n_baskets_pre": "Number of trips",
            "camp_product_share_pre": "Spend share on campaign products",
            "n_camp_products_bought": "Campaign products already bought",
            "is_type_a": "Campaign type A", "promo_share_pre": "Share bought on promo",
            "private_share_pre": "Private label share", "is_type_b": "Campaign type B",
            "camp_length": "Campaign length", "spend_pre": "Total spend before",
            "camp_n_products": "Products in campaign", "n_campaigns_before": "Campaigns received before"}
coef = pd.read_csv(f"{GOLD}/redemption_lr_coefficients.csv", index_col=0)
coef = coef.rename(index=READABLE).reset_index().rename(columns={"index": "Feature"})
coef.columns = ["Feature", "Coefficient"]
coef.to_csv(f"{OUT}/lr_coefficients.csv", index=False)

# --- 4) Targeting curve: % of households targeted -> % of redeemers reached ---
s = pd.read_csv(f"{GOLD}/redemption_test_scores.csv")
APPROACHES = {"Highest spenders (current practice)": "score_spend",
              "Past redemptions": "score_past",
              "Logistic regression model": "score_lr"}
n_red = s["label"].sum()
rows = []
for name, col in APPROACHES.items():
    ranked = s.sort_values(col, ascending=False).reset_index(drop=True)
    rows.append({"approach": name, "pct": 0, "share_found": 0.0, "precision": None})
    for pct in range(5, 101, 5):
        top = ranked.head(round(len(ranked) * pct / 100))
        rows.append({"approach": name, "pct": pct,
                     "share_found": top["label"].sum() / n_red,
                     "precision": top["label"].mean()})
pd.DataFrame(rows).round(4).to_csv(f"{OUT}/capture_curve.csv", index=False)

print("Exported:", sorted(os.listdir(OUT)))