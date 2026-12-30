from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("SparkSaveTest").master("local[*]").getOrCreate()

data = [(1, "Keerti"), (2, "Spark"), (3, "Churn")]
df = spark.createDataFrame(data, ["id", "name"])

try:
    df.write.mode("overwrite").csv("spark_save_test")
    print("SUCCESS: Spark saved the test data!")
except Exception as e:
    print("SAVE FAILED:")
    print(str(e)[:2000])
finally:
    spark.stop()
