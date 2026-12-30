
from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    StringIndexer,
    OneHotEncoder,
    VectorAssembler
)
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator
)

# 1. Create Spark Session
spark = SparkSession.builder \
    .appName("CustomerChurnPrediction") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# 2. Load Dataset
df = spark.read.csv(
    "cleaned_churn.csv",
    header=True,
    inferSchema=True
)

# 3. Define categorical and numerical columns
categorical_cols = [
    "gender", "Partner", "Dependents",
    "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod"
]

numerical_cols = [
    "SeniorCitizen", "tenure",
    "MonthlyCharges", "TotalCharges"
]

# 4. Convert categorical columns into numeric indexes
indexers = [
    StringIndexer(
        inputCol=c,
        outputCol=c + "_index",
        handleInvalid="keep"
    )
    for c in categorical_cols
]

# 5. One Hot Encoding
encoder = OneHotEncoder(
    inputCols=[c + "_index" for c in categorical_cols],
    outputCols=[c + "_encoded" for c in categorical_cols]
)

# 6. Convert target column into numeric format
label_indexer = StringIndexer(
    inputCol="Churn",
    outputCol="label",
    stringOrderType="alphabetAsc"
)

# 7. Combine all features
assembler = VectorAssembler(
    inputCols=[
        c + "_encoded" for c in categorical_cols
    ] + numerical_cols,
    outputCol="features"
)

# 8. Create Logistic Regression Model
lr = LogisticRegression(
    featuresCol="features",
    labelCol="label",
    maxIter=100
)

# 9. Create Machine Learning Pipeline
pipeline = Pipeline(
    stages=indexers + [
        encoder,
        label_indexer,
        assembler,
        lr
    ]
)

# 10. Split Dataset
train_data, test_data = df.randomSplit(
    [0.8, 0.2],
    seed=42
)

print("Training Records:", train_data.count())
print("Testing Records:", test_data.count())

# 11. Train Model
model = pipeline.fit(train_data)

print("\nModel Training Completed Successfully!")

# 12. Make Predictions
predictions = model.transform(test_data)

print("\nSample Predictions:")
predictions.select(
    "Churn", "prediction", "probability"
).show(10, truncate=False)

# 13. Evaluate Accuracy
accuracy_evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="accuracy"
)

accuracy = accuracy_evaluator.evaluate(predictions)

# 14. Evaluate AUC
auc_evaluator = BinaryClassificationEvaluator(
    labelCol="label",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderROC"
)

auc = auc_evaluator.evaluate(predictions)

# 15. Confusion Matrix
print("\n========== CONFUSION MATRIX ==========")

confusion_matrix = predictions.groupBy(
    "label"
).pivot(
    "prediction", [0.0, 1.0]
).count().na.fill(0)

confusion_matrix.show()

# 16. Precision, Recall and F1-score
precision_evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="precisionByLabel",
    metricLabel=1.0
)

recall_evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="recallByLabel",
    metricLabel=1.0
)

f1_evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="fMeasureByLabel",
    metricLabel=1.0
)

precision = precision_evaluator.evaluate(predictions)
recall = recall_evaluator.evaluate(predictions)
f1 = f1_evaluator.evaluate(predictions)


print("\n========== MODEL PERFORMANCE ==========")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("ROC-AUC:", round(auc, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1-Score:", round(f1, 4))