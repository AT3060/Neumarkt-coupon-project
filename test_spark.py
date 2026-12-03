import os, sys
os.environ["PYSPARK_PYTHON"] = sys.executable        # Spark uses the same Python as your venv
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession, functions as F

spark = (SparkSession.builder
         .appName("test")
         .master("local[*]")                # use all CPU cores of your PC
         .config("spark.driver.memory", "4g")
         .getOrCreate())

df = spark.createDataFrame(
    [(1, "Milch", 1.29), (1, "Brot", 2.49), (2, "Käse", 3.99)],
    ["household_id", "product", "price"])

df.groupBy("household_id").agg(F.sum("price").alias("total")).show()

df.write.mode("overwrite").parquet("data/test_parquet")   # tests the saving step
print("Saved OK:", spark.read.parquet("data/test_parquet").count(), "rows")

spark.stop()