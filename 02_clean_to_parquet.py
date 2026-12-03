import os, sys
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession, functions as F

spark = (SparkSession.builder
         .appName("neumarkt-clean")
         .master("local[*]")
         .config("spark.driver.memory", "4g")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

RAW = "data/raw"
CLEAN = "data/clean"

# --- 1) Our own schemas: column names (lowercase) and types, in the file's column order ---
SCHEMAS = {
    "campaign_desc":    "description STRING, campaign INT, start_day INT, end_day INT",
    "campaign_table":   "description STRING, household_key INT, campaign INT",
    "coupon":           "coupon_upc BIGINT, product_id INT, campaign INT",
    "coupon_redempt":   "household_key INT, day INT, coupon_upc BIGINT, campaign INT",
    "hh_demographic":   "age_desc STRING, marital_status_code STRING, income_desc STRING, "
                        "homeowner_desc STRING, hh_comp_desc STRING, household_size_desc STRING, "
                        "kid_category_desc STRING, household_key INT",
    "product":          "product_id INT, manufacturer INT, department STRING, brand STRING, "
                        "commodity_desc STRING, sub_commodity_desc STRING, curr_size_of_product STRING",
    "transaction_data": "household_key INT, basket_id BIGINT, day INT, product_id INT, quantity INT, "
                        "sales_value DOUBLE, store_id INT, retail_disc DOUBLE, trans_time INT, "
                        "week_no INT, coupon_disc DOUBLE, coupon_match_disc DOUBLE",
    "causal_data":      "product_id INT, store_id INT, week_no INT, display STRING, mailer STRING",
}

def folder_size_mb(path):
    total = 0
    for root, _, files in os.walk(path):
        total += sum(os.path.getsize(os.path.join(root, f)) for f in files)
    return total / 1024**2

for name, schema in SCHEMAS.items():
    # --- 2) Read the CSV with our schema ---
    df = (spark.read
          .option("header", True)
          .option("mode", "FAILFAST")      # stop with an error if a value doesn't fit the type
          .schema(schema)
          .csv(f"{RAW}/{name}.csv"))

    # --- 3) Trim spaces in all text columns, turn empty strings into real nulls ---
    for col, dtype in df.dtypes:
        if dtype == "string":
            df = df.withColumn(col, F.when(F.trim(F.col(col)) == "", None)
                                     .otherwise(F.trim(F.col(col))))

    # --- 4) Data quality report ---
    df = df.cache()                        # keep in memory: we use df several times below
    n = df.count()
    n_dupes = n - df.dropDuplicates().count()
    nulls = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).first().asDict()
    nulls = {c: v for c, v in nulls.items() if v > 0}

    print("=" * 70)
    print(f"{name}: {n:,} rows | duplicates: {n_dupes:,} | nulls: {nulls if nulls else 'none'}")

    if name == "transaction_data":
        df.select(
            F.countDistinct("household_key").alias("households"),
            F.countDistinct("basket_id").alias("baskets"),
            F.min("day").alias("first_day"), F.max("day").alias("last_day"),
            F.sum((F.col("quantity") == 0).cast("int")).alias("qty_zero"),
            F.sum((F.col("sales_value") <= 0).cast("int")).alias("sales_le_zero"),
            F.round(F.sum("sales_value"), 2).alias("total_sales"),
        ).show(truncate=False)

    # --- 5) Save as Parquet ---
    out = f"{CLEAN}/{name}"
    df.write.mode("overwrite").parquet(out)
    print(f"   CSV: {os.path.getsize(f'{RAW}/{name}.csv')/1024**2:8.1f} MB  ->  "
          f"Parquet: {folder_size_mb(out):8.1f} MB")
    df.unpersist()                         # free the memory again

spark.stop()