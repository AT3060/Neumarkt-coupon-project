import os, sys
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

import pandas as pd
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array

spark = (SparkSession.builder
         .appName("neumarkt-redemption-model")
         .master("local[*]")
         .config("spark.driver.memory", "4g")
         .config("spark.sql.shuffle.partitions", "8")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

GOLD = "data/gold"
df = (spark.read.parquet(f"{GOLD}/redemption_dataset")
      .withColumn("is_type_a", (F.col("camp_type") == "TypeA").cast("double"))
      .withColumn("is_type_b", (F.col("camp_type") == "TypeB").cast("double")))

FEATURES = ["spend_pre", "n_baskets_pre", "spend_last_8w", "recency_pre",
            "n_coupon_uses_pre", "promo_share_pre", "private_share_pre",
            "camp_product_share_pre", "n_camp_products_bought", "n_redemptions_pre",
            "n_campaigns_before", "camp_n_coupons", "camp_n_products", "camp_length",
            "is_type_a", "is_type_b"]

# --- 1) Time-based split: earlier campaigns = train, later campaigns = test ---
cutoff = df.approxQuantile("start_day", [0.7], 0.0)[0]
train = df.filter(F.col("start_day") < cutoff)
test = df.filter(F.col("start_day") >= cutoff)

print(f"\nSplit at campaign start day {cutoff:.0f}")
for name, d in [("Train", train), ("Test", test)]:
    r = d.agg(F.count("*").alias("n"), F.avg("label").alias("rate"),
              F.countDistinct("campaign").alias("camps")).first()
    print(f"  {name}: {r['n']:,} pairs from {r['camps']} campaigns, redemption rate {r['rate']:.3f}")

# --- 2) Class weights: redeemers are rare, so give them more weight ---
pos_rate = train.agg(F.avg("label")).first()[0]
w_pos = (1 - pos_rate) / pos_rate
train = train.withColumn("weight", F.when(F.col("label") == 1, w_pos).otherwise(1.0))
print(f"  Weight for redeemers: {w_pos:.1f}")

# --- 3) Two models ---
lr_model = Pipeline(stages=[
    VectorAssembler(inputCols=FEATURES, outputCol="raw_features"),
    StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True),
    LogisticRegression(featuresCol="features", labelCol="label", weightCol="weight",
                       maxIter=100, regParam=0.01),
]).fit(train)

gbt_model = Pipeline(stages=[
    VectorAssembler(inputCols=FEATURES, outputCol="features"),
    GBTClassifier(featuresCol="features", labelCol="label", weightCol="weight",
                  maxIter=100, maxDepth=4, stepSize=0.1, seed=42),
]).fit(train)

# --- 4) Score the test set: models + baselines ---
keys = ["household_key", "campaign"]
scored = (test.select(*keys, "camp_type", "label",
                      F.col("spend_pre").cast("double").alias("score_spend"),
                      F.col("n_redemptions_pre").cast("double").alias("score_past"))
          .join(lr_model.transform(test)
                .select(*keys, vector_to_array("probability")[1].alias("score_lr")), keys)
          .join(gbt_model.transform(test)
                .select(*keys, vector_to_array("probability")[1].alias("score_gbt")), keys)
          .cache())

SCORES = {"Baseline: highest spend (current practice)": "score_spend",
          "Baseline: past redemptions":                 "score_past",
          "Logistic regression":                        "score_lr",
          "Gradient-boosted trees":                     "score_gbt"}

pdf = scored.toPandas()
base_rate = pdf["label"].mean()
n_redeemers = pdf["label"].sum()

rows = []
for name, col in SCORES.items():
    ev = BinaryClassificationEvaluator(rawPredictionCol=col, labelCol="label")
    top = pdf.sort_values(col, ascending=False).head(int(len(pdf) * 0.2))   # top 20% by score
    rows.append({"model": name,
                 "roc_auc": ev.evaluate(scored, {ev.metricName: "areaUnderROC"}),
                 "pr_auc":  ev.evaluate(scored, {ev.metricName: "areaUnderPR"}),
                 "precision_top20": top["label"].mean(),
                 "lift_top20": top["label"].mean() / base_rate,
                 "redeemers_found_top20": top["label"].sum() / n_redeemers})
res = pd.DataFrame(rows).round(3)

pd.set_option("display.width", 200)
print(f"\nTest set: {len(pdf):,} pairs, base redemption rate {base_rate:.3f}\n")
print(res.to_string(index=False))

# --- 5) What drives the predictions? ---
imp = (pd.Series(gbt_model.stages[-1].featureImportances.toArray(), index=FEATURES)
       .sort_values(ascending=False).round(3))
coef = (pd.Series(lr_model.stages[-1].coefficients.toArray(), index=FEATURES)
        .sort_values(key=abs, ascending=False).round(3))
print("\nGradient-boosted trees: feature importance\n", imp.to_string())
print("\nLogistic regression: coefficients (standardised features)\n", coef.to_string())

# --- 6) Save ---
res.to_csv(f"{GOLD}/redemption_model_results.csv", index=False)
imp.to_csv(f"{GOLD}/redemption_feature_importance.csv", header=["importance"])
coef.to_csv(f"{GOLD}/redemption_lr_coefficients.csv", header=["coefficient"])
pdf.to_csv(f"{GOLD}/redemption_test_scores.csv", index=False)
gbt_model.write().overwrite().save("models/redemption_gbt")
print("\nSaved results to data/gold and the model to models/redemption_gbt")
spark.stop()
