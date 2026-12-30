
import streamlit as st
from pyspark.sql import SparkSession

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

@st.cache_resource
def load_model():
    spark = SparkSession.builder \
        .appName("ChurnPredictionApp") \
        .master("local[*]") \
        .getOrCreate()

    spark.sparkContext.setLogLevel("ERROR")

    from pyspark.ml import PipelineModel

    model = PipelineModel.load("churn_model")
    return spark, model


st.title("📊 Customer Churn Prediction System")
st.write("Predict whether a customer is likely to leave a telecom service.")

try:
    spark, model = load_model()
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

st.subheader("Enter Customer Details")

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.number_input("Tenure (months)", 0, 72, 12)
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )
        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

    with col2:
        security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )
        backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )
        protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )
        support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )
        tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )
        movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )
        paperless = st.selectbox(
            "Paperless Billing", ["Yes", "No"]
        )

    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    monthly = st.number_input(
        "Monthly Charges ($)", min_value=0.0, value=70.0
    )

    total = st.number_input(
        "Total Charges ($)", min_value=0.0, value=840.0
    )

    submitted = st.form_submit_button(
        "Predict Customer Churn"
    )



if submitted:

    customer = {
        "Churn": "No",
        "gender": gender,
        "SeniorCitizen": int(senior),
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": float(monthly),
        "TotalCharges": float(total)
    }

    try:
        st.info("Analyzing customer details...")

        input_df = spark.createDataFrame([customer])
        result = model.transform(input_df).first()

        prediction = int(result["prediction"])
        churn_probability = float(result["probability"][1]) * 100

        st.subheader("Customer Churn Prediction Result")

        if prediction == 1:
            st.error("⚠️ Customer is likely to CHURN!")
        else:
            st.success("✅ Customer is NOT likely to churn!")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Churn Probability", f"{churn_probability:.2f}%")

        with col2:
            st.metric(
                "Prediction",
                "Churn" if prediction == 1 else "No Churn"
            )

        st.progress(min(max(churn_probability / 100, 0.0), 1.0))

    except Exception as e:
        st.error("Prediction failed.")
        st.exception(e)
