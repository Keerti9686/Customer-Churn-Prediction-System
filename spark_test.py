
from pyspark.sql import SparkSession

# Create Spark Session
spark = SparkSession.builder \
    .appName("CustomerChurnAnalysis") \
    .master("local[*]") \
    .getOrCreate()

print("Spark Session Created Successfully!")

# Display Spark version
print("Spark Version:", spark.version)

# Load cleaned dataset
df = spark.read.csv(
    "cleaned_churn.csv",
    header=True,
    inferSchema=True
)

# Display dataset information
print("\nTotal Records:", df.count())

print("\nDataset Schema:")
df.printSchema()

print("\nFirst 5 Records:")
df.show(5, truncate=False)

# Stop Spark
spark.stop()
