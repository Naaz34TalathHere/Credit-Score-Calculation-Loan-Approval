import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import joblib

# ------------------ CREDIT SCORE MODEL ------------------
print("Training Credit Score Model...")
credit = pd.read_csv("credit_score.csv")

# encode categorical features
le = LabelEncoder()
for col in ['Gender','Education','Marital Status','Home Ownership','Credit Score']:
    credit[col] = le.fit_transform(credit[col].astype(str))

X1 = credit.drop("Credit Score", axis=1)
y1 = credit["Credit Score"]

X1 = pd.get_dummies(X1, drop_first=True)

X1_train, X1_test, y1_train, y1_test = train_test_split(X1, y1, test_size=0.2, random_state=42)

rf = RandomForestClassifier(n_estimators=50, random_state=42)
rf.fit(X1_train, y1_train)
joblib.dump(rf, "credit_model.pkl")
print("Saved credit_model.pkl")

# ------------------ LOAN APPROVAL MODEL ------------------
print("Training Loan Approval Model...")
loan = pd.read_csv("loan_approval_dataset.csv")

# map target
loan['loan_status'] = loan['loan_status'].str.strip().map({'Approved':1,'Rejected':0})

# drop loan_id
if 'loan_id' in loan.columns:
    loan = loan.drop('loan_id', axis=1)

# encode categorical and make dummies
loan['education'] = loan['education'].astype(str)
loan['self_employed'] = loan['self_employed'].astype(str)
loan = pd.get_dummies(loan, drop_first=True)

X2 = loan.drop('loan_status', axis=1)
y2 = loan['loan_status']

X2_train, X2_test, y2_train, y2_test = train_test_split(X2, y2, test_size=0.2, random_state=42)

logreg = LogisticRegression(max_iter=500)
logreg.fit(X2_train, y2_train)
joblib.dump(logreg, "loan_model.pkl")
print("Saved loan_model.pkl")
