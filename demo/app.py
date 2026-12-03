import os
import gradio as gr
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
seg = pd.read_csv(os.path.join(BASE, "segments.csv"))
impact = pd.read_csv(os.path.join(BASE, "campaign_impact.csv"))
coef = pd.read_csv(os.path.join(BASE, "lr_coefficients.csv"))
curve = pd.read_csv(os.path.join(BASE, "capture_curve.csv"))
BASE_RATE = curve.loc[curve.pct == 100, "precision"].iloc[0]

SEG_COLORS = ["#2b6cb0", "#38a169", "#d69e2e", "#c53030"]
SEG_METRICS = [c for c in seg.columns if c != "Segment"]


def clean_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)


# ---------- Tab 1: segments ----------
def segment_chart(metric):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(seg["Segment"], seg[metric], color=SEG_COLORS)
    ax.set_title(metric)
    ax.tick_params(axis="x", labelsize=9)
    clean_axes(ax)
    fig.tight_layout()
    return fig


# ---------- Tab 2: campaign impact ----------
def impact_view(camp_type):
    d = impact[impact.camp_type == camp_type]
    table = (d[["segment", "n_treated", "n_control", "naive_diff", "did_per_week",
                "p_value", "redemption_rate"]]
             .rename(columns={"segment": "Segment", "n_treated": "Targeted",
                              "n_control": "Not targeted",
                              "naive_diff": "Naive difference ($/week)",
                              "did_per_week": "DiD effect ($/week)",
                              "p_value": "p-value", "redemption_rate": "Redemption rate"}))
    d2 = d[d.segment != "ALL (naive mix)"]
    x = list(range(len(d2)))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar([i - 0.2 for i in x], d2.naive_diff, width=0.4, color="#a0aec0",
           label="Naive comparison")
    ax.bar([i + 0.2 for i in x], d2.did_per_week, width=0.4, color="#2b6cb0",
           label="Difference-in-differences")
    ax.set_xticks(x)
    ax.set_xticklabels(d2.segment, fontsize=9)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("$ per household per week")
    ax.legend(frameon=False)
    clean_axes(ax)
    fig.tight_layout()
    return table, fig


# ---------- Tab 3: targeting simulator ----------
def simulate(pct):
    pct = int(pct)
    sub = curve[curve.pct == pct]
    lines = [f"### Coupons sent to the top {pct}% of households", "",
             "| Approach | Share of all redeemers reached | Redemption rate in target group |",
             "|---|---|---|"]
    for _, r in sub.iterrows():
        lines.append(f"| {r.approach} | {r.share_found:.0%} | {r.precision:.0%} |")
    lines.append(f"| Random selection | {pct}% | {BASE_RATE:.0%} |")

    fig, ax = plt.subplots(figsize=(8, 4))
    for name, g in curve.groupby("approach", sort=False):
        ax.plot(g.pct, g.share_found * 100, linewidth=2, label=name)
    ax.plot([0, 100], [0, 100], "--", color="grey", label="Random selection")
    ax.axvline(pct, color="black", linewidth=0.8)
    ax.set_xlabel("% of households receiving coupons")
    ax.set_ylabel("% of all redeemers reached")
    ax.legend(frameon=False, fontsize=9)
    clean_axes(ax)
    fig.tight_layout()
    return "\n".join(lines), fig


# ---------- Tab 4: model drivers ----------
def drivers_chart():
    d = coef.sort_values("Coefficient")
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#2b6cb0" if v > 0 else "#c53030" for v in d.Coefficient]
    ax.barh(d.Feature, d.Coefficient, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Effect on redemption chance (standardised coefficient)")
    clean_axes(ax)
    fig.tight_layout()
    return fig


INTRO = """
# Neumarkt Coupon Analytics
Analysis of two years of grocery shopping data (2,500 households, 2.6M receipt lines,
30 coupon campaigns), built with PySpark. *Neumarkt is a fictional retailer; the data is the
public dunnhumby "The Complete Journey" dataset. Not affiliated with any real retailer.*
"""

IMPACT_TEXT = """
Targeted households already spent much more **before** the campaigns, so a naive comparison
(grey) mostly shows who was selected. Difference-in-differences (blue) compares the **change**
in spend against similar households in the same segment. No segment shows a significant
increase in total spend.
"""

SIM_TEXT = """
For 8 later campaigns (test data), households are ranked by each approach. Move the slider to
see how many of the actual redeemers each approach reaches with the same number of coupons.
"""

with gr.Blocks(title="Neumarkt Coupon Analytics") as demo:
    gr.Markdown(INTRO)

    with gr.Tab("Customer segments"):
        gr.Dataframe(seg, interactive=False)
        metric = gr.Dropdown(SEG_METRICS, value="Spend 2 yrs ($)", label="Compare segments by")
        seg_plot = gr.Plot(segment_chart("Spend 2 yrs ($)"))
        metric.change(segment_chart, metric, seg_plot)

    with gr.Tab("Campaign impact"):
        gr.Markdown(IMPACT_TEXT)
        ctype = gr.Dropdown(["TypeA", "TypeB", "TypeC"], value="TypeA", label="Campaign type")
        t0, f0 = impact_view("TypeA")
        imp_table = gr.Dataframe(t0, interactive=False)
        imp_plot = gr.Plot(f0)
        ctype.change(impact_view, ctype, [imp_table, imp_plot])

    with gr.Tab("Coupon targeting simulator"):
        gr.Markdown(SIM_TEXT)
        slider = gr.Slider(5, 100, value=20, step=5, label="% of households receiving coupons")
        m0, s0 = simulate(20)
        sim_text = gr.Markdown(m0)
        sim_plot = gr.Plot(s0)
        slider.change(simulate, slider, [sim_text, sim_plot])

    with gr.Tab("What drives redemption"):
        gr.Markdown("Coefficients of the logistic regression. Blue raises the chance of "
                    "redeeming, red lowers it. Features are standardised, so bars are comparable.")
        gr.Plot(drivers_chart())

if __name__ == "__main__":
    demo.launch()