import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pyngrok import ngrok

# ---------- 1. Load your saved model components ----------
# In a production environment, you would use try/except for loading, but for this context, we assume files exist.
imputer = joblib.load("imputer.pkl")
scaler = joblib.load("scaler.pkl")
kmeans = joblib.load("kmeans_segment.pkl")
model = joblib.load("stacked_attrition_model.pkl")

# ---------- 2. All features your model expects ----------
# The 'Attrition' column MUST be removed here because it was the target variable (y)
# and was dropped from the feature set (X) before fitting the transformers.
columns = ['Age','BusinessTravel','DailyRate','Department','DistanceFromHome',
           'Education','EducationField','EmployeeCount','EmployeeNumber','EnvironmentSatisfaction',
           'Gender','HourlyRate','JobInvolvement','JobLevel','JobRole','JobSatisfaction','MaritalStatus',
           'MonthlyIncome','MonthlyRate','NumCompaniesWorked','Over18','OverTime','PercentSalaryHike',
           'PerformanceRating','RelationshipSatisfaction','StandardHours','StockOptionLevel','TotalWorkingYears',
           'TrainingTimesLastYear','WorkLifeBalance','YearsAtCompany','YearsInCurrentRole','YearsSinceLastPromotion',
           'YearsWithCurrManager']

# ---------- 3. Streamlit UI (Improved Aesthetic) ----------
st.set_page_config(page_title="Employee Attrition Prediction", layout="centered")

st.markdown("""
    <style>
    .stApp {
        background-color: #f7f9fc;
    }
    .main-title {
        color: #1e3a8a;
        text-align: center;
        font-weight: 700;
    }
    .stButton>button {
        background-color: #3b82f6;
        color: white;
        font-weight: bold;
        border-radius: 0.5rem;
        padding: 0.75rem 1.5rem;
        transition: background-color 0.3s;
    }
    .stButton>button:hover {
        background-color: #2563eb;
    }
    </style>
    """, unsafe_allow_html=True)

st.markdown('<h1 class="main-title">🔮 Employee Attrition Risk Assessment</h1>', unsafe_allow_html=True)
st.markdown("Enter the employee's key characteristics below to predict their 1-year attrition risk.")

# Layout the inputs in two columns
col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 18, 60, 30)
    job_satisfaction = st.selectbox("Job Satisfaction (1=Low, 4=High)", [1,2,3,4])
    work_life_balance = st.selectbox("Work Life Balance (1=Poor, 4=Excellent)", [1,2,3,4])
    gender = st.selectbox("Gender", ["Male","Female"])

with col2:
    income = st.number_input("Monthly Income ($)", 1000, 20000, 5000, step=500)
    years_at_company = st.slider("Years at Company", 0, 40, 3)
    overtime = st.selectbox("OverTime", ["Yes","No"])


# ---------- 4. Predict button ----------
if st.button("Calculate Attrition Risk"):
    # Fill all features using user input + defaults
    # NOTE: 'Attrition' is removed from this dictionary
    input_data = {
        'Age': age,
        'BusinessTravel':'Travel_Rarely',
        'DailyRate':1000,
        'Department':'Research & Development',
        'DistanceFromHome':5,
        'Education':3,
        'EducationField':'Life Sciences',
        'EmployeeCount':1,
        'EmployeeNumber':1,
        'EnvironmentSatisfaction':3,
        'Gender': gender,
        'HourlyRate':60,
        'JobInvolvement':3,
        'JobLevel':2,
        'JobRole':'Research Scientist',
        'JobSatisfaction': job_satisfaction,
        'MaritalStatus':'Single',
        'MonthlyIncome': income,
        'MonthlyRate':20000,
        'NumCompaniesWorked':2,
        'Over18':'Y',
        'OverTime': overtime,
        'PercentSalaryHike':15,
        'PerformanceRating':3,
        'RelationshipSatisfaction':3,
        'StandardHours':80,
        'StockOptionLevel':0,
        'TotalWorkingYears':5,
        'TrainingTimesLastYear':2,
        'WorkLifeBalance': work_life_balance,
        'YearsAtCompany': years_at_company,
        'YearsInCurrentRole':2,
        'YearsSinceLastPromotion':0,
        'YearsWithCurrManager':2
    }

    # Ensure the DataFrame only contains the features
    df = pd.DataFrame([input_data], columns=columns)

    # ---------- 5. Preprocessing (Must match training sequence) ----------
    
    # 5a. Label Encode categorical variables (manually simulate the notebook's preprocessing)
    # The Imputer/Scaler were fitted on fully encoded (numeric) data. 
    # Therefore, ALL object columns MUST be converted to their integer representations now.
    
    # NOTE: These mappings are derived by assuming LabelEncoder processes unique string values alphabetically.
    
    # Binary and User-Input Columns
    df['Gender'] = df['Gender'].replace({'Male': 1, 'Female': 0})
    df['OverTime'] = df['OverTime'].replace({'Yes': 1, 'No': 0})
    
    # Fixed Categorical Columns (must be encoded to avoid the ValueError)
    df['BusinessTravel'] = df['BusinessTravel'].replace({'Non-Travel': 0, 'Travel_Frequently': 1, 'Travel_Rarely': 2})
    df['Department'] = df['Department'].replace({'Human Resources': 0, 'Research & Development': 1, 'Sales': 2})
    
    # EducationField: 'Life Sciences' is typically 1 (alphabetical mapping)
    df['EducationField'] = df['EducationField'].replace({'Life Sciences': 1})
    
    # JobRole: 'Research Scientist' is typically 6
    df['JobRole'] = df['JobRole'].replace({'Research Scientist': 6})

    # MaritalStatus: 'Single' is typically 2
    df['MaritalStatus'] = df['MaritalStatus'].replace({'Divorced': 0, 'Married': 1, 'Single': 2})

    # Over18: Only has 'Y', which encodes to 0
    df['Over18'] = df['Over18'].replace({'Y': 0})
        
    # 5b. Impute (fills missing values, though our input has none)
    df = pd.DataFrame(imputer.transform(df), columns=df.columns)
    
    # 5c. Scale (Crucial step)
    df = pd.DataFrame(scaler.transform(df), columns=df.columns)
    
    # 5d. Add KMeans segment feature
    df['segment'] = kmeans.predict(df)
    
    # Get the feature names in the correct order after segment addition (optional but safe)
    X_train_cols = [
        'Age', 'BusinessTravel', 'DailyRate', 'Department', 'DistanceFromHome', 
        'Education', 'EducationField', 'EmployeeCount', 'EmployeeNumber', 'EnvironmentSatisfaction', 
        'Gender', 'HourlyRate', 'JobInvolvement', 'JobLevel', 'JobRole', 'JobSatisfaction', 
        'MaritalStatus', 'MonthlyIncome', 'MonthlyRate', 'NumCompaniesWorked', 'Over18', 
        'OverTime', 'PercentSalaryHike', 'PerformanceRating', 'RelationshipSatisfaction', 
        'StandardHours', 'StockOptionLevel', 'TotalWorkingYears', 'TrainingTimesLastYear', 
        'WorkLifeBalance', 'YearsAtCompany', 'YearsInCurrentRole', 'YearsSinceLastPromotion', 
        'YearsWithCurrManager', 'segment' # 'segment' is the last one added
    ]
    df = df[X_train_cols]


    # ---------- 6. Prediction ----------
    try:
        prob = model.predict_proba(df)[:,1]
        # Attrition (1) or No Attrition (0). We use 0.5 as threshold
        pred = 1 if prob[0] > 0.5 else 0

        risk_level = "High Risk" if prob[0] > 0.3 else "Low Risk"
        risk_color = "red" if prob[0] > 0.3 else "green"

        st.success(f"✅ Prediction Complete")
        st.markdown(f"""
            <div style="background-color: #e0f2fe; padding: 15px; border-radius: 10px; border-left: 5px solid {risk_color}; margin-top: 20px;">
                <h3 style="color: #1e3a8a; margin-top: 0;">Attrition Risk Status: <span style="color: {risk_color};">{risk_level}</span></h3>
                <p style="font-size: 1.2rem;">
                    The calculated probability of attrition for this employee is 
                    <strong style="color: #047857;">{prob[0]*100:.2f}%</strong>.
                </p>
            </div>
            """, unsafe_allow_html=True)

    except Exception as e:
        st.error(f"Prediction Error: {e}")


# ---------- 7. Start Ngrok ----------
# NOTE: Removed hardcoded ngrok token, as per best practice, 
# and assuming the Canvas environment handles port forwarding or a public URL.
# If you need ngrok, ensure you use the correct token and configuration for your runtime environment.
# ngrok.set_auth_token("YOUR_NGROK_TOKEN")
# public_url = ngrok.connect(8501)
# st.write(f"🌐 Public URL (Ngrok): {public_url}")


# ---------- 8. RUN STREAMLIT INFO ----------
st.markdown("---")
st.code("# To run this app locally:\n# streamlit run app.py", language='python')

# ---------- 4. RUN STREAMLIT ----------
# Just run this file:
# streamlit run app.py
