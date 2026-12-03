import os, sys
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession, functions as F

spark = (SparkSession.builder
         .appName("neumarkt-redemption-dataset")
         .master("local[*]")
         .config("spark.driver.memory", "4g")
         .config("spark.sql.shuffle.partitions", "8")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

SILVER, GOLD = "data/silver", "data/gold"

t = spark.read.parquet(f"{SILVER}/transactions").filter(~F.col("is_non_grocery"))
camp_desc = (spark.read.parquet(f"{SILVER}/campaign_desc")
             .select("campaign", F.col("description").alias("camp_type"), "start_day", "end_day"))
camp_table = spark.read.parquet(f"{SILVER}/campaign_table").select("household_key", "campaign").distinct()
coupon = spark.read.parquet(f"{SILVER}/coupon")
redempt = spark.read.parquet(f"{SILVER}/coupon_redempt")

# --- 1) One row per (household, campaign) that the household received ---
pairs = camp_table.join(camp_desc, "campaign")

# --- 2) Target: did the household redeem at least one coupon of this campaign? ---
label = (redempt.select("household_key", "campaign").distinct()
         .withColumn("label", F.lit(1.0)))
pairs = (pairs.join(label, ["household_key", "campaign"], "left")
              .fillna(0.0, subset=["label"]))

# --- 3) Campaign features ---
camp_feats = (coupon.groupBy("campaign")
              .agg(F.countDistinct("coupon_upc").alias("camp_n_coupons"),
                   F.countDistinct("product_id").alias("camp_n_products")))
pairs = (pairs.join(camp_feats, "campaign", "left")
              .withColumn("camp_length", F.col("end_day") - F.col("start_day") + 1))

# --- 4) Purchase history BEFORE the campaign start ---
camp_products = (coupon.select("campaign", "product_id").distinct()
                 .withColumn("is_camp_product", F.lit(1)))

hist = (t.join(F.broadcast(pairs.select("household_key", "campaign", "start_day")), "household_key")
         .filter(F.col("day") < F.col("start_day"))                      # no data leakage
         .join(camp_products, ["campaign", "product_id"], "left")
         .fillna(0, subset=["is_camp_product"]))

buy = ~F.col("is_coupon_line")                                           # real purchases only
camp_prod = F.col("is_camp_product") == 1

hist_feats = (hist.groupBy("household_key", "campaign")
    .agg(F.sum(F.when(buy, F.col("sales_value"))).alias("spend_pre"),
         F.countDistinct(F.when(buy, F.col("basket_id"))).alias("n_baskets_pre"),
         F.max("day").alias("last_day_pre"),
         F.sum(F.when(buy & (F.col("day") >= F.col("start_day") - 56),
                      F.col("sales_value"))).alias("spend_last_8w"),
         F.sum((F.col("coupon_disc") < 0).cast("int")).alias("n_coupon_uses_pre"),
         F.avg(F.when(buy, (F.col("retail_disc") < 0).cast("int"))).alias("promo_share_pre"),
         F.sum(F.when(buy & (F.col("brand") == "Private"), F.col("sales_value"))).alias("private_spend_pre"),
         F.sum(F.when(buy & camp_prod, F.col("sales_value"))).alias("camp_product_spend_pre"),
         F.countDistinct(F.when(buy & camp_prod, F.col("product_id"))).alias("n_camp_products_bought")))

# --- 5) Redemptions in EARLIER campaigns ---
p = pairs.select("household_key", F.col("campaign").alias("this_campaign"), "start_day")
past_red = (redempt.join(p, "household_key")
            .filter(F.col("day") < F.col("start_day"))
            .groupBy("household_key", F.col("this_campaign").alias("campaign"))
            .agg(F.count("*").alias("n_redemptions_pre")))

# --- 6) Number of campaigns received BEFORE this one ---
other = pairs.select("household_key", F.col("start_day").alias("other_start"))
prior = (p.join(other, "household_key")
          .filter(F.col("other_start") < F.col("start_day"))
          .groupBy("household_key", F.col("this_campaign").alias("campaign"))
          .agg(F.count("*").alias("n_campaigns_before")))

# --- 7) Put everything together ---
COUNT_COLS = ["spend_pre", "n_baskets_pre", "spend_last_8w", "n_coupon_uses_pre",
              "promo_share_pre", "n_camp_products_bought", "n_redemptions_pre",
              "n_campaigns_before", "private_share_pre", "camp_product_share_pre"]

data = (pairs.join(hist_feats, ["household_key", "campaign"], "left")
             .join(past_red,   ["household_key", "campaign"], "left")
             .join(prior,      ["household_key", "campaign"], "left")
             .withColumn("recency_pre", F.coalesce(F.col("start_day") - F.col("last_day_pre"),
                                                   F.col("start_day")))
             .withColumn("private_share_pre", F.col("private_spend_pre") / F.col("spend_pre"))
             .withColumn("camp_product_share_pre", F.col("camp_product_spend_pre") / F.col("spend_pre"))
             .drop("last_day_pre", "private_spend_pre", "camp_product_spend_pre")
             .fillna(0, subset=COUNT_COLS))

data = data.cache()
n = data.count()
print(f"\nModel dataset: {n:,} household-campaign pairs, {len(data.columns)} columns")

print("Redemption rate by campaign type:")
(data.groupBy("camp_type")
     .agg(F.count("*").alias("pairs"), F.round(F.avg("label"), 3).alias("redemption_rate"))
     .orderBy("camp_type").show())

print("Average feature values: redeemers (1) vs non-redeemers (0):")
(data.groupBy("label")
     .agg(*[F.round(F.avg(c), 2).alias(c) for c in
            ["spend_pre", "n_baskets_pre", "recency_pre", "n_coupon_uses_pre",
             "n_redemptions_pre", "camp_product_share_pre", "n_camp_products_bought"]])
     .orderBy("label").show(truncate=False))

data.write.mode("overwrite").parquet(f"{GOLD}/redemption_dataset")
print("Saved data/gold/redemption_dataset")
spark.stop()