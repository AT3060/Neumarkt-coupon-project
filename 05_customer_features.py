import os, sys
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession, Window, functions as F

spark = (SparkSession.builder
         .appName("neumarkt-features")
         .master("local[*]")
         .config("spark.driver.memory", "4g")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

SILVER, GOLD = "data/silver", "data/gold"

t = spark.read.parquet(f"{SILVER}/transactions")
MAX_DAY = t.agg(F.max("day")).first()[0]          # last day in the data (711)

# Real grocery purchases only: no coupon lines, no fuel
purchases = t.filter(~F.col("is_coupon_line") & ~F.col("is_non_grocery"))

# --- 1) Basket level: one row per receipt ---
baskets = (purchases.groupBy("household_key", "basket_id")
           .agg(F.min("day").alias("day"),
                F.sum("sales_value").alias("basket_value"),
                F.sum("quantity").alias("basket_items")))

# Window function: days since the household's previous shopping trip
w = Window.partitionBy("household_key").orderBy("day", "basket_id")
baskets = baskets.withColumn("days_since_prev", F.col("day") - F.lag("day").over(w))

basket_feats = (baskets.groupBy("household_key")
    .agg(F.count("*").alias("n_baskets"),
         F.round(F.avg("basket_value"), 2).alias("avg_basket_value"),
         F.round(F.avg("basket_items"), 1).alias("avg_items_per_basket"),
         F.min("day").alias("first_day"),
         F.max("day").alias("last_day"),
         F.round(F.avg("days_since_prev"), 1).alias("avg_days_between_trips"))
    .withColumn("recency_days", F.lit(MAX_DAY) - F.col("last_day")))

# --- 2) Line level: what and how they buy ---
line_feats = (purchases.groupBy("household_key")
    .agg(F.round(F.sum("sales_value"), 2).alias("total_spend"),
         F.countDistinct("product_id").alias("n_distinct_products"),
         F.countDistinct("department").alias("n_departments"),
         F.round(F.sum(F.when(F.col("brand") == "Private", F.col("sales_value")).otherwise(0))
                 / F.sum("sales_value"), 3).alias("private_label_share"),
         F.round(F.avg((F.col("retail_disc") < 0).cast("int")), 3).alias("share_items_on_promo"),
         F.sum(F.col("is_free_item").cast("int")).alias("n_free_items")))

# --- 3) Coupon behaviour (uses ALL lines, including coupon lines) ---
coupon_feats = (t.groupBy("household_key")
    .agg(F.sum((F.col("coupon_disc") < 0).cast("int")).alias("n_coupon_uses"),
         F.round(-F.sum("coupon_disc"), 2).alias("coupon_savings")))

# --- 4) Spend per department as columns (pivot) ---
TOP_DEPTS = ["GROCERY", "PRODUCE", "MEAT", "MEAT-PCKGD", "DRUG GM", "DELI", "PASTRY"]
dept = (purchases.filter(F.col("department").isin(TOP_DEPTS))
        .groupBy("household_key")
        .pivot("department", TOP_DEPTS)
        .agg(F.sum("sales_value"))
        .fillna(0))
for d in TOP_DEPTS:
    dept = dept.withColumnRenamed(d, "spend_" + d.lower().replace("-", "_").replace(" ", "_"))

# --- 5) Campaigns received, coupons redeemed, demographics ---
camp = (spark.read.parquet(f"{SILVER}/campaign_table")
        .groupBy("household_key").agg(F.countDistinct("campaign").alias("n_campaigns_received")))
red = (spark.read.parquet(f"{SILVER}/coupon_redempt")
       .groupBy("household_key").agg(F.count("*").alias("n_redemptions")))
demo = (spark.read.parquet(f"{SILVER}/hh_demographic")
        .select("household_key", "age_desc", "income_desc", "household_size_desc"))

# --- 6) Join everything into one table ---
features = (basket_feats
    .join(line_feats,   "household_key", "left")
    .join(coupon_feats, "household_key", "left")
    .join(dept,         "household_key", "left")
    .join(camp,         "household_key", "left")
    .join(red,          "household_key", "left")
    .join(demo,         "household_key", "left")
    .fillna(0, subset=["n_campaigns_received", "n_redemptions"])
    .withColumn("has_demographics", F.col("age_desc").isNotNull()))

# turn department spend into shares of total spend
for c in [c for c in features.columns if c.startswith("spend_")]:
    features = (features.withColumn(c.replace("spend_", "share_"),
                                    F.round(F.coalesce(F.col(c), F.lit(0)) / F.col("total_spend"), 3))
                        .drop(c))

features = features.cache()
print(f"\nCustomer feature table: {features.count():,} households, {len(features.columns)} columns\n")
features.select("n_baskets", "avg_basket_value", "avg_days_between_trips", "recency_days",
                "total_spend", "private_label_share", "share_items_on_promo",
                "n_coupon_uses", "n_redemptions").describe().show(truncate=False)
features.show(3, vertical=True)

# --- 7) Save: Parquet for Spark, CSV so you can open it in Excel ---
features.write.mode("overwrite").parquet(f"{GOLD}/customer_features")
os.makedirs(GOLD, exist_ok=True)
features.toPandas().to_csv(f"{GOLD}/customer_features.csv", index=False)
print("Saved to data/gold/customer_features (Parquet) and customer_features.csv")

spark.stop()