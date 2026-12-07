"""
For the survival prediction, we used permutation importance.
Permutation importance tells you how much the model relies on a feature to make good predictions. 
It does not tell you how much that feature changes risk. In a linear model, a feature's coefficient is its effect per unit. 

Importance depends on the coefficient and on how much the feature varies across patients:
- Small coefficient, but the feature varies a lot between patients: it can still matter a fair amount for prediction.
- Large coefficient, but almost everyone has the same value (like a rare category): it barely matters for prediction.

The purpose of this code is to describe the percentages as "how much the model depends on this feature for ranking patients," 
not "how much this feature contributes to risk." 
For effect size and direction, we will use a Cox proportional hazards model. 
It gives hazard ratios, which are true effect sizes with confidence intervals, under the proportional hazards assumption.
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

X_cox = pd.read_csv(r'C:\Users\Ramzi Work\Documents\vscodeTest\METABRIC BC\X.csv')
y_df = pd.read_csv(r'C:\Users\Ramzi Work\Documents\vscodeTest\METABRIC BC\y_mortality.csv')

#This ensures that patients who are living aren't considered as "living forever" for risk prediction
y_surv = Surv.from_arrays(event=(y_df["Overall Survival Status"] == "Deceased"),
                          time=y_df["Overall Survival (Months)"])

#Seperating numerical and categorical columns
num_cols = X_cox.select_dtypes(include=np.number).columns.tolist()
cat_cols = [c for c in X_cox.columns if c not in num_cols]

#One hot encoding, imputing, and now this time scaling as well as it's necessary for cox.
preprocess = ColumnTransformer([
    ("num", Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ]), num_cols),
    ("cat", Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("ohe", OneHotEncoder(drop="first", sparse_output=False,
                              handle_unknown="ignore")),
    ]), cat_cols),
])

#Cox model creation, which includes a small ridge penalty (L2 regularization)
cox = Pipeline([
    ("prep", preprocess),
    ("cox", CoxPHSurvivalAnalysis(alpha=0.1)),
])

#Splitting
X_train, X_test, y_train, y_test = train_test_split(
    X_cox, y_surv, test_size=0.2, stratify=y_surv["event"], random_state=42
)

#Fitting
cox.fit(X_train, y_train)

#Evaluating preformance using C-Index
risk = cox.predict(X_test)
print("Test C-index:", concordance_index_censored(
    y_test["event"], y_test["time"], risk)[0])


"""
Hazard Ratios:
Unlike previously how we calculated feature importance by scrambling each column, we are now calculating hazard ratios.
A hazard ratio measures how a predictor multiplies the hazard rate (instantaneous rate at which an event occurs at time 
given no event has happened yet) while adjusting for other variables.
Simply put, the coefficient of a column is the model's raw number for a column. It says which way the column pushes risk and how hard.
The hazard ratio is the same number made easier to read.
An HR = 1 means no effect. An HR > 1 is a high risk of death while < 1 is a lower risk.
HR = 1.5 means 50% higher risk of death while HR = 0.5 means 50% lower risk.
"""

names = cox.named_steps["prep"].get_feature_names_out()
coefs = cox.named_steps["cox"].coef_
hr = pd.DataFrame({"coef": coefs, "hazard_ratio": np.exp(coefs)}, index=names)
hr = hr.reindex(hr["coef"].abs().sort_values(ascending=False).index)

print(hr)


"""
Current output:

Test C-index: 0.659590138277697
                                                        coef  hazard_ratio
cat__Tumor Other Histologic Subtype_Metaplastic     0.826005      2.284175
cat__Cancer Type Detailed_Metaplastic Breast Ca...  0.826005      2.284175
cat__Type of Breast Surgery_Missing                 0.776716      2.174321
cat__ICD10_C50.919                                  0.630110      1.877817
cat__Tumor Other Histologic Subtype_Other          -0.617706      0.539180
num__Age at Diagnosis                               0.565752      1.760771
cat__Tumor Other Histologic Subtype_Tubular/ cr... -0.548994      0.577530
cat__Chemotherapy_Yes                               0.441669      1.555300
cat__Tumor Other Histologic Subtype_Missing        -0.400837      0.669759
cat__Tumor Other Histologic Subtype_Medullary      -0.342726      0.709832
cat__ER Status_Positive                            -0.287581      0.750076
cat__Cancer Type Detailed_Breast Angiosarcoma      -0.283614      0.753057
cat__Pam50 + Claudin-low subtype_Normal             0.272261      1.312930
cat__Pam50 + Claudin-low subtype_claudin-low       -0.263055      0.768700
cat__HER2 Status_Positive                           0.224491      1.251685
cat__Pam50 + Claudin-low subtype_LumB               0.203263      1.225395
num__Lymph nodes examined positive                  0.178188      1.195050
cat__Type of Breast Surgery_Mastectomy              0.177956      1.194773
cat__Cellularity_Low                                0.156524      1.169439
num__missingindicator_Mutation Count               -0.119846      0.887057
cat__Cancer Type Detailed_Invasive Breast Carci... -0.117223      0.889387
num__missingindicator_Lymph nodes examined posi...  0.114487      1.121298
num__Tumor Size                                     0.114363      1.121159
cat__Radio Therapy_Yes                             -0.108600      0.897090
num__Neoplasm Histologic Grade                      0.101295      1.106603
cat__Cancer Type Detailed_Breast Invasive Ducta...  0.094352      1.098946
cat__Cancer Type Detailed_Breast Invasive Lobul...  0.083036      1.086580
cat__Tumor Other Histologic Subtype_Lobular         0.083036      1.086580
cat__Cellularity_Missing                            0.075735      1.078677
cat__Pam50 + Claudin-low subtype_Her2               0.074257      1.077084
cat__Pam50 + Claudin-low subtype_NC                 0.068497      1.070898
cat__Tumor Other Histologic Subtype_Mixed           0.066441      1.068698
cat__Cancer Type Detailed_Breast Mixed Ductal a...  0.066441      1.068698
num__missingindicator_Tumor Size                   -0.065511      0.936588
cat__Cancer Type Detailed_Breast Invasive Mixed... -0.051290      0.950003
cat__Tumor Other Histologic Subtype_Mucinous       -0.051290      0.950003
cat__ICD10_C50.912                                  0.046918      1.048036
num__Cohort                                         0.040545      1.041378
num__missingindicator_Neoplasm Histologic Grade    -0.038159      0.962560
cat__Cellularity_Moderate                           0.033561      1.034131
cat__PR Status_Positive                            -0.029078      0.971341
num__Mutation Count                                -0.016001      0.984126
cat__Hormone Therapy_Yes                            0.010776      1.010834
cat__Pam50 + Claudin-low subtype_LumA              -0.008276      0.991758
"""