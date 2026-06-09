# Employee Attrition prediction using Ensemble learning models
This project provides a robust, interactive web application built with Streamlit to predict employee attrition (churn). The core predictor is a sophisticated Stacked and Voting Ensemble Model designed for maximum stability and accuracy.

## Installation & Setup

1. Requirements

The project requires the standard Python data science stack, Streamlit, and pyngrok for deployment.
You can install all required packages using pip:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn imbalanced-learn joblib streamlit pyngrok
```

2. Data

Place the dataset "WA_Fn-UseC_-HR-Employee-Attrition.csv" in the project root directory alongside the model scripts.
(https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset?resource=download)

## Usage

Running the application is a two-step process: first, training the model (to create the necessary files), and second, launching the Streamlit app.

Step A: Generate Model Artifacts
Run the main Python script to train the ensemble model and save the required files (.pkl artifacts) that the web app relies on.

```python 
python Predictor.py
```

Step B: Launch the Web App
Execute the Streamlit command from your terminal:

```python
streamlit run app.py
```

The interactive application will open in your browser, displaying the local URL (e.g., http://localhost:8501).

Model Details (For Reference)
The predictor uses a two-layer ensemble (Stacking + Voting) trained on data that underwent Label Encoding, Median Imputation, IQR Outlier Capping, SMOTE balancing, and feature creation via KMeans clustering.