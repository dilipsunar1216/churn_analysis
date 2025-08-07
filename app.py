import streamlit as st
import pandas as pd
import joblib

# Load the trained pipeline
model = joblib.load('churn_model_pipeline.pkl')

# Set the title of the web app
st.title('ConnectSphere Customer Churn Prediction')

st.write("This app predicts whether a customer is likely to churn. Please enter the customer's details below.")

# Create input fields for user to enter data
# We need to create inputs for all the features our model was trained on.
# For simplicity, we'll create a few key ones. A real app would have all of them.

# Numerical Inputs
tenure = st.slider('Tenure (months)', 0, 72, 24)
monthly_charges = st.number_input('Monthly Charges', min_value=0.0, max_value=200.0, value=70.0)
total_charges = st.number_input('Total Charges', min_value=0.0, max_value=10000.0, value=1500.0)

# Categorical Inputs
contract = st.selectbox('Contract', ['Month-to-month', 'One year', 'Two year'])
payment_method = st.selectbox('Payment Method', ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'])
internet_service = st.selectbox('Internet Service', ['DSL', 'Fiber optic', 'No'])

# To keep it simple, we'll set default values for other categorical features
# In a full app, you would create inputs for all of these
other_features = {
    'gender': 'Male',
    'SeniorCitizen': 0,
    'Partner': 'Yes',
    'Dependents': 'No',
    'PhoneService': 'Yes',
    'MultipleLines': 'No',
    'OnlineSecurity': 'No',
    'OnlineBackup': 'Yes',
    'DeviceProtection': 'No',
    'TechSupport': 'No',
    'StreamingTV': 'No',
    'StreamingMovies': 'No',
    'PaperlessBilling': 'Yes'
}


# When the 'Predict' button is clicked
if st.button('Predict Churn'):
    # Create a DataFrame from the user's inputs
    input_data = {
        'tenure': [tenure],
        'MonthlyCharges': [monthly_charges],
        'TotalCharges': [total_charges],
        'Contract': [contract],
        'PaymentMethod': [payment_method],
        'InternetService': [internet_service]
    }
    
    # Add the other default features
    input_data.update(other_features)
    
    # Ensure the order of columns matches the training data
    column_order = model.named_steps['preprocessor'].transformers_[0][2] + model.named_steps['preprocessor'].transformers_[1][2]
    input_df = pd.DataFrame(input_data)
    
    # Make a prediction
    prediction = model.predict(input_df)[0]
    prediction_proba = model.predict_proba(input_df)[0][1] # Probability of churn

    # Display the result
    st.subheader('Prediction Result')
    if prediction == 1:
        st.error(f'This customer is LIKELY to churn (Churn Probability: {prediction_proba:.2%})')
        st.write("Recommendation: Offer a loyalty discount or a contract upgrade.")
    else:
        st.success(f'This customer is UNLIKELY to churn (Churn Probability: {prediction_proba:.2%})')