import os, sys
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

import pandas as pd
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator

spark = (SparkSession.builder
         .appName("neumarkt-segmentation")
         .master("local[*]")
         .config("spark.driver.memory", "4g")
         .config("spark.sql.shuffle.partitions", "8")     # small data -> fewer partitions
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

GOLD = "data/gold"
df = spark.read.parquet(f"{GOLD}/customer_features")

# --- 1) Choose the behaviour features for clustering ---
LOG_COLS = ["n_baskets", "avg_basket_value", "avg_items_per_basket", "avg_days_between_trips",
            "recency_days", "total_spend", "n_distinct_products", "n_coupon_uses"]
SHARE_COLS = ["private_label_share", "share_items_on_promo", "share_grocery", "share_produce",
              "share_meat", "share_meat_pckgd", "share_drug_gm", "share_deli", "share_pastry"]

# households with only 1 basket have no "days between trips": use the largest gap observed
max_gap = df.agg(F.max("avg_days_between_trips")).first()[0]
df = df.fillna({"avg_days_between_trips": max_gap})

# --- 2) Log transform for skewed columns ---
for c in LOG_COLS:
    df = df.withColumn(f"log_{c}", F.log1p(F.col(c)))
FEATURES = [f"log_{c}" for c in LOG_COLS] + SHARE_COLS

# --- 3) Put features into one vector and standardise them ---
prep = Pipeline(stages=[
    VectorAssembler(inputCols=FEATURES, outputCol="raw_features"),
    StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True),
]).fit(df)
data = prep.transform(df).cache()

evaluator = ClusteringEvaluator(featuresCol="features", predictionCol="cluster",
                                metricName="silhouette")

if len(sys.argv) == 1:
    # --- 4a) MODE 1: test k = 2..8 ---
    print("\n k | silhouette | within-cluster cost")
    print("---+------------+--------------------")
    for k in range(2, 9):
        model = KMeans(featuresCol="features", predictionCol="cluster", k=k, seed=42).fit(data)
        sil = evaluator.evaluate(model.transform(data))
        print(f" {k} |   {sil:.3f}    | {model.summary.trainingCost:,.0f}")
    print("\nChoose k, then run:  python 06_segmentation.py <k>")

else:
    # --- 4b) MODE 2: build k segments, describe and save them ---
    K = int(sys.argv[1])
    model = KMeans(featuresCol="features", predictionCol="cluster", k=K, seed=42).fit(data)
    seg = model.transform(data)
    print(f"\nk = {K}, silhouette = {evaluator.evaluate(seg):.3f}")

    # average ORIGINAL (not logged) values per segment -> easy to interpret
    profile_cols = LOG_COLS + SHARE_COLS + ["n_campaigns_received", "n_redemptions"]
    profile = (seg.groupBy("cluster")
               .agg(F.count("*").alias("households"),
                    *[F.round(F.avg(c), 3).alias(c) for c in profile_cols])
               .orderBy("cluster")
               .toPandas()
               .set_index("cluster"))

    pd.set_option("display.width", 200)
    print("\nSegment profiles (rows = features, columns = segments):\n")
    print(profile.T.to_string())

    seg.select("household_key", "cluster").write.mode("overwrite").parquet(f"{GOLD}/segments")
    seg.select("household_key", "cluster").toPandas().to_csv(f"{GOLD}/segments.csv", index=False)
    profile.to_csv(f"{GOLD}/segment_profiles.csv")
    print("\nSaved data/gold/segments and segment_profiles.csv")

spark.stop()