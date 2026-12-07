"""
This algorithm creates a Machine Learning model to predict the risk of death of a patient diagnosed with Breast Cancer.
Categorical Variables are one-hot encoded and missing values are imputed.
The model used is Random Forest.
The target variables are "Overall Survival Status" and "Overall Survival Status (Months)", the model marks 1 as Deceased, 0 as Living.
For patients who are not deceased, the model doesn't consider them "alive forever". It just tells the model that this patient has 
survived for a long time.
Almost every line contains an explanation.
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv


X = pd.read_csv('X.csv')
y_df = pd.read_csv('y_mortality.csv')

#This ensures that patients who are living aren't considered as "living forever" for risk prediction
y_surv = Surv.from_arrays(event=(y_df["Overall Survival Status"] == "Deceased"),
                          time=y_df["Overall Survival (Months)"])

#Seperating numerical and categorical columns
num_cols = X.select_dtypes(include=np.number).columns.tolist()
cat_cols = [c for c in X.columns if c not in num_cols]

#One hot encoding and imputing
preprocess = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_cols),
    ("cat", Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ]), cat_cols),
])

#Creating the RF model, parameters haven't been evaluated by me yet
model = Pipeline([
    ("prep", preprocess),
    ("rf", RandomSurvivalForest(n_estimators=300, min_samples_leaf=10, n_jobs=-1)),
])

import joblib
from sksurv.metrics import concordance_index_censored
from sklearn.inspection import permutation_importance

#Splitting
X_train, X_test, y_train_surv, y_test_surv = train_test_split(
    X, y_surv, test_size=0.2, stratify=y_surv["event"], random_state=42
)


model.fit(X_train, y_train_surv)

#Evaluating preformance using C-Index
risk = model.predict(X_test) #higher number means higher risk
cindex = concordance_index_censored(
    y_test_surv["event"], y_test_surv["time"], risk
)[0]
print("Test C-index:", cindex) #0.5 = random, 1.0 = perfect

"""
Feature importance:
You want to know which of your original columns (age, tumor size, grade, etc) the model relies on most. 
The way to find out: scramble one column, see how much worse the model gets, and repeat for every column. 
A big drop means the model needed that column.
"""

#This does the scrambling. For each column in X_test:
#-Shuffle that column's values randomly across patients, which breaks its link to survival
#-Score the model again (using the C-index)
#-Importance = original score minus shuffled score
perm = permutation_importance(
    model, X_test, y_test_surv, n_repeats=10, random_state=42, n_jobs=-1
)
#Because I pass the model, it shuffled the original columns (not the encoded ones)

#perm.importances_mean is just a list of numbers, the average drop per column
#This line attaches the column names to them so you can tell which number belongs to which feature
imp = pd.Series(perm.importances_mean, index=X_test.columns)
#Sorts from most important to least
sorted = imp.sort_values(ascending=False)

#Negative values created from these are noise, and so we make them 0
sorted = sorted.clip(lower=0)

#Turns the raw values into weights that add up to 1 (100%)
#For example, if one feature has 0.03 and the total is 0.10, its weight is 0.30 (30%)
weights = sorted / sorted.sum()

#Dataframe conversion
weights_df = pd.DataFrame({
    "weight": weights,
    "percent": (weights * 100).round(2),
})
print(weights_df)

#Exporting weights in case
#weights_df.to_csv('survival_feature_weights.csv')

#Exporting model
#joblib.dump(model, "rsf_breast_cancer_os.joblib")


"""
Current output:

Test C-index: 0.6947027305702344
                                  weight  percent
Age at Diagnosis                0.329585    32.96
Lymph nodes examined positive   0.248719    24.87
Tumor Size                      0.140114    14.01
Pam50 + Claudin-low subtype     0.061389     6.14
ICD10                           0.038697     3.87
PR Status                       0.035791     3.58
HER2 Status                     0.030478     3.05
Cohort                          0.026630     2.66
Type of Breast Surgery          0.024145     2.41
Hormone Therapy                 0.015206     1.52
Chemotherapy                    0.014274     1.43
Neoplasm Histologic Grade       0.012744     1.27
Mutation Count                  0.010670     1.07
ER Status                       0.008141     0.81
Cellularity                     0.001786     0.18
Cancer Type Detailed            0.001630     0.16
Tumor Other Histologic Subtype  0.000000     0.00
Radio Therapy                   0.000000     0.00
"""
