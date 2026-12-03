import os, sys
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

import pandas as pd
from scipy import stats
from pyspark.sql import SparkSession, functions as F

spark = (SparkSession.builder
         .appName("neumarkt-campaign-impact")
         .master("local[*]")
         .config("spark.driver.memory", "4g")
         .config("spark.sql.shuffle.partitions", "8")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

SILVER, GOLD = "data/silver", "data/gold"
SEGMENT_NAMES = {2: "Loyal Core", 3: "Frequent Top-up", 0: "Stock-up Bargain Hunters", 1: "Lapsing"}

t = spark.read.parquet(f"{SILVER}/transactions")
MAX_DAY = t.agg(F.max("day")).first()[0]
purchases = (t.filter(~F.col("is_coupon_line") & ~F.col("is_non_grocery"))
              .select("household_key", "day", "sales_value"))

# --- 1) Campaign windows: "during" = campaign period, "pre" = same length right before ---
camps = (spark.read.parquet(f"{SILVER}/campaign_desc")
         .withColumnRenamed("description", "camp_type")
         .withColumn("end_eff", F.least(F.col("end_day"), F.lit(MAX_DAY)))   # data ends at day 711
         .withColumn("length", F.col("end_eff") - F.col("start_day") + 1)
         .withColumn("pre_start", F.col("start_day") - F.col("length"))
         .filter((F.col("pre_start") >= 1) & (F.col("length") > 0)))
print(f"\nUsable campaigns: {camps.count()} of 30")

# --- 2) Spend per household, campaign and period ---
win = (purchases.join(F.broadcast(camps),
                      (F.col("day") >= F.col("pre_start")) & (F.col("day") <= F.col("end_eff")))
       .withColumn("period", F.when(F.col("day") < F.col("start_day"), "pre").otherwise("during"))
       .groupBy("campaign", "camp_type", "length", "household_key")
       .pivot("period", ["pre", "during"])
       .agg(F.sum("sales_value"))
       .fillna(0)
       .filter(F.col("pre") > 0)                                  # active before the campaign
       .withColumn("pre_week",    F.col("pre")    / F.col("length") * 7)
       .withColumn("during_week", F.col("during") / F.col("length") * 7)
       .withColumn("change",      F.col("during_week") - F.col("pre_week")))

# --- 3) Who was targeted, who redeemed, which segment ---
treated  = (spark.read.parquet(f"{SILVER}/campaign_table")
            .select("campaign", "household_key").distinct().withColumn("treated", F.lit(1)))
redeemed = (spark.read.parquet(f"{SILVER}/coupon_redempt")
            .select("campaign", "household_key").distinct().withColumn("redeemed", F.lit(1)))
segments = spark.read.parquet(f"{GOLD}/segments")

panel = (win.join(treated,  ["campaign", "household_key"], "left")
            .join(redeemed, ["campaign", "household_key"], "left")
            .join(segments, "household_key", "left")
            .fillna(0, subset=["treated", "redeemed"]))

pdf = panel.select("campaign", "camp_type", "household_key", "cluster", "treated",
                   "redeemed", "pre_week", "during_week", "change").toPandas()
pdf["segment"] = pdf["cluster"].map(SEGMENT_NAMES)
print(f"Household-campaign pairs: {len(pdf):,} (treated: {int(pdf.treated.sum()):,})")

# --- 4) Difference-in-differences + Welch t-test ---
def did_row(g, ctype, seg):
    tr, co = g[g.treated == 1], g[g.treated == 0]
    if len(tr) < 20 or len(co) < 20:          # too few households for a fair test
        return None
    _, p = stats.ttest_ind(tr.change, co.change, equal_var=False)
    return {"camp_type": ctype, "segment": seg,
            "n_treated": len(tr), "n_control": len(co),
            "naive_diff": tr.during_week.mean() - co.during_week.mean(),
            "pre_treated": tr.pre_week.mean(), "pre_control": co.pre_week.mean(),
            "change_treated": tr.change.mean(), "change_control": co.change.mean(),
            "did_per_week": tr.change.mean() - co.change.mean(),
            "p_value": p,
            "redemption_rate": tr.redeemed.mean()}

rows = []
for ctype, g in pdf.groupby("camp_type"):
    rows.append(did_row(g, ctype, "ALL (naive mix)"))
    for seg, gs in g.groupby("segment"):
        rows.append(did_row(gs, ctype, seg))
res = pd.DataFrame([r for r in rows if r is not None]).round(3)

pd.set_option("display.width", 250)
print("\nCampaign impact (spend in $ per household per week):\n")
print(res.to_string(index=False))

res.to_csv(f"{GOLD}/campaign_impact.csv", index=False)
print("\nSaved data/gold/campaign_impact.csv")
spark.stop()