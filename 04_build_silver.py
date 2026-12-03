import os, sys
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession, functions as F

spark = (SparkSession.builder
         .appName("neumarkt-silver")
         .master("local[*]")
         .config("spark.driver.memory", "4g")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

CLEAN, SILVER = "data/clean", "data/silver"
NON_GROCERY_DEPTS = ["KIOSK-GAS", "MISC SALES TRAN"]

# --- 1) Product: fill the 15 missing descriptions ---
p = (spark.read.parquet(f"{CLEAN}/product")
     .fillna({"department": "UNKNOWN", "commodity_desc": "UNKNOWN",
              "sub_commodity_desc": "UNKNOWN"}))

# --- 2) Transactions: remove errors, add product info and flags ---
t = spark.read.parquet(f"{CLEAN}/transaction_data")
n_before = t.count()

t = t.filter(~((F.col("quantity") == 0) & (F.col("sales_value") > 0)))   # decision 3

t = (t.join(p.select("product_id", "department", "commodity_desc", "brand"),
            on="product_id", how="left")
      .fillna({"department": "UNKNOWN", "commodity_desc": "UNKNOWN", "brand": "UNKNOWN"})
      .withColumn("is_coupon_line", (F.col("quantity") == 0) & (F.col("sales_value") == 0))   # decision 1
      .withColumn("is_free_item",   (F.col("quantity") > 0)  & (F.col("sales_value") == 0))   # decision 2
      .withColumn("is_non_grocery", F.col("department").isin(NON_GROCERY_DEPTS)
                                    | (F.col("commodity_desc") == "COUPON/MISC ITEMS"))       # decision 4
      .withColumn("used_coupon", F.col("coupon_disc") < 0)
      .withColumn("total_discount", F.round(F.col("retail_disc") + F.col("coupon_disc")
                                            + F.col("coupon_match_disc"), 2)))

t = t.cache()
n_after = t.count()
print(f"\nTransactions: {n_before:,} -> {n_after:,} rows (removed {n_before - n_after:,})")

print("Rows and sales per flag combination:")
(t.groupBy("is_coupon_line", "is_free_item", "is_non_grocery")
  .agg(F.count("*").alias("rows"), F.round(F.sum("sales_value"), 2).alias("sales"))
  .orderBy(F.desc("rows"))
  .show())

t.write.mode("overwrite").parquet(f"{SILVER}/transactions")
p.write.mode("overwrite").parquet(f"{SILVER}/product")

# --- 3) Coupon: remove duplicates (decision 5) ---
c = spark.read.parquet(f"{CLEAN}/coupon")
c_dedup = c.dropDuplicates()
print(f"Coupon: {c.count():,} -> {c_dedup.count():,} rows")
c_dedup.write.mode("overwrite").parquet(f"{SILVER}/coupon")

# --- 4) The other tables need no changes: copy them into silver ---
for name in ["campaign_desc", "campaign_table", "coupon_redempt", "hh_demographic", "causal_data"]:
    spark.read.parquet(f"{CLEAN}/{name}").write.mode("overwrite").parquet(f"{SILVER}/{name}")
    print(f"Copied {name}")

t.unpersist()
spark.stop()