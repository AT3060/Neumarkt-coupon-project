import os, sys, glob
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession

spark = (SparkSession.builder
         .appName("neumarkt-explore")
         .master("local[*]")
         .config("spark.driver.memory", "4g")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")   # hide WARN messages

for path in sorted(glob.glob("data/raw/*.csv")):
    name = os.path.basename(path)
    df = (spark.read
          .option("header", True)          # first row = column names
          .option("inferSchema", True)     # let Spark guess types (int, double, ...)
          .csv(path))
    print("=" * 70)
    print(f"{name}:  {df.count():,} rows, {len(df.columns)} columns")
    df.printSchema()
    df.show(3, truncate=False)

spark.stop()
