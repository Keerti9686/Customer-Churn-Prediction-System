
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, count, avg, round, when
)

# Create Spark Session
spark = SparkSession.builder \
    .appName("ChurnSparkAnalysis") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# Load dataset
df = spark.read.csv(
    "cleaned_churn.csv",
    header=True,
    inferSchema=True
)

print("\n========== 1. DATASET SUMMARY ==========")
print("Total Customers:", df.count())
print("Total Columns:", len(df.columns))

# 2. Churn Distribution
print("\n========== 2. CHURN DISTRIBUTION ==========")

df.groupBy("Churn") \
    .agg(count("*").alias("Total Customers")) \
    .show()

# 3. Churn Percentage
print("\n========== 3. CHURN PERCENTAGE ==========")

total = df.count()

df.groupBy("Churn") \
    .agg(
        round(count("*") * 100 / total, 2)
        .alias("Percentage")
    ).show()

# 4. Churn by Contract
print("\n========== 4. CHURN BY CONTRACT ==========")

df.groupBy("Contract", "Churn") \
    .count() \
    .orderBy("Contract", "Churn") \
    .show()

# 5. Average Monthly Charges
print("\n========== 5. AVERAGE MONTHLY CHARGES ==========")

df.groupBy("Churn") \
    .agg(
        round(avg("MonthlyCharges"), 2)
        .alias("Average Monthly Charges")
    ).show()

# 6. Average Customer Tenure
print("\n========== 6. AVERAGE TENURE ==========")

df.groupBy("Churn") \
    .agg(
        round(avg("tenure"), 2)
        .alias("Average Tenure")
    ).show()

# 7. Spark SQL
print("\n========== 7. SPARK SQL ANALYSIS ==========")

df.createOrReplaceTempView("customers")

result = spark.sql("""
    SELECT Contract,
           COUNT(*) AS Total_Customers,
           SUM(CASE WHEN Churn = 'Yes'
               THEN 1 ELSE 0 END) AS Churned_Customers
    FROM customers
    GROUP BY Contract
    ORDER BY Churned_Customers DESC
""")

result.show()

print("\nSpark Analysis Completed Successfully!")

spark.stop()
