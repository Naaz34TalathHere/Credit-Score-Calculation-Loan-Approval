from flask import Flask, render_template, request
import pandas as pd, joblib

app = Flask(__name__)

credit_model = joblib.load("credit_model.pkl")
loan_model = joblib.load("loan_model.pkl")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Collect form fields
    # For credit prediction
    age = int(request.form.get('age',0))
    gender = request.form.get('gender','Male')
    income = float(request.form.get('income',0))
    education = request.form.get('education','Graduate')
    marital = request.form.get('marital','Single')
    children = int(request.form.get('children',0))
    home = request.form.get('home','Owned')

    # Prepare credit df
    credit_df = pd.DataFrame([{
        'Age': age,
        'Gender': gender,
        'Income': income,
        'Education': education,
        'Marital Status': marital,
        'Number of Children': children,
        'Home Ownership': home
    }])
    credit_df = pd.get_dummies(credit_df)
    # align columns with training (simple approach: missing cols -> add zeros)
    for c in credit_model.feature_names_in_:
        if c not in credit_df.columns:
            credit_df[c] = 0
    credit_df = credit_df[credit_model.feature_names_in_]

    credit_pred = credit_model.predict(credit_df)[0]
    # decode label to string (simple mapping used in training: 0/1/2 -> depends)
    credit_map = {0:'High',1:'Low',2:'Medium'}
    credit_label = credit_map.get(int(credit_pred),'Unknown')

    # For loan prediction
    loan_amount = float(request.form.get('loan_amount',0))
    loan_term = int(request.form.get('loan_term',0))
    cibil = float(request.form.get('cibil',0))
    income_annum = float(request.form.get('income_annum',income))
    res_assets = float(request.form.get('res_assets',0))
    comm_assets = float(request.form.get('comm_assets',0))
    lux_assets = float(request.form.get('lux_assets',0))
    bank_asset = float(request.form.get('bank_asset',0))
    education_l = education
    self_emp = request.form.get('self_employed','No')

    loan_df = pd.DataFrame([{
        'no_of_dependents': children,
        'education': education_l,
        'self_employed': self_emp,
        'income_annum': income_annum,
        'loan_amount': loan_amount,
        'loan_term': loan_term,
        'cibil_score': cibil,
        'residential_assets_value': res_assets,
        'commercial_assets_value': comm_assets,
        'luxury_assets_value': lux_assets,
        'bank_asset_value': bank_asset
    }])
    loan_df = pd.get_dummies(loan_df)
    for c in loan_model.feature_names_in_:
        if c not in loan_df.columns:
            loan_df[c] = 0
    loan_df = loan_df[loan_model.feature_names_in_]
    loan_pred = loan_model.predict(loan_df)[0]
    loan_label = 'Approved' if int(loan_pred)==1 else 'Rejected'

    return render_template('result.html', credit=credit_label, loan=loan_label)

if __name__ == '__main__':
    app.run(debug=True)
