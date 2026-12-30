
import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned dataset
df = pd.read_csv("cleaned_churn.csv")

# Create output folder
import os
os.makedirs("eda_results", exist_ok=True)

# 1. Churn Distribution
churn_counts = df["Churn"].value_counts()

plt.figure(figsize=(7, 5))
churn_counts.plot(kind="bar")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig("eda_results/churn_distribution.png")
plt.show()

# 2. Churn by Contract Type
contract_churn = pd.crosstab(
    df["Contract"], df["Churn"], normalize="index"
) * 100

contract_churn.plot(kind="bar", figsize=(8, 5))
plt.title("Churn Rate by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Percentage (%)")
plt.tight_layout()
plt.savefig("eda_results/contract_churn.png")
plt.show()

# 3. Churn by Payment Method
payment_churn = pd.crosstab(
    df["PaymentMethod"], df["Churn"], normalize="index"
) * 100

payment_churn.plot(kind="bar", figsize=(9, 5))
plt.title("Churn Rate by Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Percentage (%)")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig("eda_results/payment_churn.png")
plt.show()

# 4. Monthly Charges by Churn
plt.figure(figsize=(7, 5))

for status in ["No", "Yes"]:
    values = df[df["Churn"] == status]["MonthlyCharges"]
    plt.hist(values, bins=30, alpha=0.5, label=status)

plt.title("Monthly Charges vs Churn")
plt.xlabel("Monthly Charges")
plt.ylabel("Number of Customers")
plt.legend(title="Churn")
plt.tight_layout()
plt.savefig("eda_results/monthly_charges.png")
plt.show()

# 5. Tenure by Churn
plt.figure(figsize=(7, 5))

df.boxplot(column="tenure", by="Churn")
plt.title("Customer Tenure vs Churn")
plt.suptitle("")
plt.xlabel("Churn")
plt.ylabel("Tenure (Months)")
plt.tight_layout()
plt.savefig("eda_results/tenure_churn.png")
plt.show()

print("\nEDA completed successfully!")
print("All graphs saved in eda_results folder.")
