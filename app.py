import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler

# --- 1. SETUP & FUNCTIONS ---
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def predict_proba(X, theta):
    # Add bias term (column of 1s) to match the training shape
    X_b = np.c_[np.ones((X.shape[0], 1)), X]
    return sigmoid(X_b @ theta)

@st.cache_data # This makes loading the data fast
def load_data():
    # Load and preprocess just like you did in training
    df = pd.read_csv("C:\Users\ryan.corcoran\Documents\CY105\Final\creditcard.csv")
    
    # Normalize Amount
    df['normAmount'] = StandardScaler().fit_transform(df['Amount'].values.reshape(-1, 1))
    df = df.drop(['Time', 'Amount'], axis=1)
    return df

# --- 2. LOAD RESOURCES ---
st.title("Credit Card Fraud Detector 🕵️‍♀️")
st.write("Enter a Transaction ID to check if it is valid or fraudulent.")

# Load Data and Model
try:
    data = load_data()
    with open('model_weights.pkl', 'rb') as f:
        theta = pickle.load(f)
    st.success("System Ready: Model and Data Loaded.")
except FileNotFoundError:
    st.error("Error: Could not find 'creditcard.csv' or 'model_weights.pkl'.")
    st.stop()

# --- 3. USER INTERFACE ---
# Create a numeric input box
transaction_id = st.number_input(
    "Enter Transaction ID (0 to 284806):", 
    min_value=0, 
    max_value=len(data)-1,
    value=0,
    step=1
)

if st.button("Check Transaction"):
    # Get the row corresponding to the ID
    row = data.iloc[transaction_id]
    
    # Separate features and actual class label
    # We drop 'Class' because the model shouldn't see the answer!
    features = row.drop('Class')
    actual_class = int(row['Class'])
    
    # Reshape for the model (1 row, many columns)
    features_matrix = features.values.reshape(1, -1)
    
    # Predict
    probability = predict_proba(features_matrix, theta)[0]
    is_fraud_pred = probability >= 0.5
    
    # Display Results
    st.divider()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Model Prediction")
        if is_fraud_pred:
            st.error(f"🚨 FRAUD DETECTED\n(Probability: {probability:.2%})")
        else:
            st.success(f"✅ Transaction Valid\n(Probability: {probability:.2%})")
            
    with col2:
        st.subheader("Actual Label")
        if actual_class == 1:
            st.write("This transaction was actually **FRAUD**.")
        else:
            st.write("This transaction was actually **VALID**.")
            
    # Show the raw data for the nerds
    st.divider()
    with st.expander("View Transaction Data Details"):
        st.dataframe(features)