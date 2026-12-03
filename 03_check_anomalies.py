import os, sys
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession, functions as F

spark = (SparkSession.builder
         .appName("neumarkt-anomalies")
         .master("local[*]")
         .config("spark.driver.memory", "4g")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

t = spark.read.parquet("data/clean/transaction_data")
p = spark.read.parquet("data/clean/product")
c = spark.read.parquet("data/clean/coupon")

# --- 1) Put every transaction row into a category ---
t = t.withColumn("case",
    F.when((F.col("quantity") == 0) & (F.col("sales_value") == 0), "qty 0 and sales 0")
     .when(F.col("quantity") == 0,  "qty 0, sales > 0")
     .when(F.col("sales_value") == 0, "sales 0, qty > 0")
     .when(F.col("sales_value") < 0,  "sales < 0")
     .otherwise("normal"))

print("\n1) Row categories")
(t.groupBy("case")
  .agg(F.count("*").alias("rows"),
       F.round(F.sum("sales_value"), 2).alias("sales"),
       F.round(F.sum("retail_disc"), 2).alias("retail_disc"),
       F.round(F.sum("coupon_disc"), 2).alias("coupon_disc"))
  .orderBy(F.desc("rows"))
  .show(truncate=False))

# --- 2) Which products are in the suspicious categories? ---
print("2) Departments of the suspicious rows")
(t.filter(F.col("case") != "normal")
  .join(p, on="product_id", how="left")
  .groupBy("case", "department")
  .count()
  .orderBy("case", F.desc("count"))
  .show(20, truncate=False))

# --- 3) Extreme quantities (outliers) ---
print("3) Largest quantities")
(t.join(p, on="product_id", how="left")
  .orderBy(F.desc("quantity"))
  .select("household_key", "quantity", "sales_value", "department", "commodity_desc")
  .show(10, truncate=False))

# --- 4) What do the coupon duplicates look like? ---
print("4) Duplicated coupon rows")
(c.groupBy(c.columns)
  .count()
  .filter(F.col("count") > 1)
  .orderBy(F.desc("count"))
  .show(5))

spark.stop()