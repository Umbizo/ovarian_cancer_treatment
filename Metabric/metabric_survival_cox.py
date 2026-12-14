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

Test C-index: 0.6591666513229364
                                                        coef  hazard_ratio
cat__Cancer Type Detailed_Metaplastic Breast Ca...  2.131514      8.427620
cat__Type of Breast Surgery_Missing                 0.792515      2.208944
cat__Cancer Type Detailed_Breast Invasive Lobul...  0.698363      2.010460
cat__Cancer Type Detailed_Breast Mixed Ductal a...  0.665767      1.945982
cat__ICD10_C50.919                                  0.624577      1.867456
cat__Cancer Type Detailed_Breast Invasive Ducta...  0.617501      1.854289
num__Age at Diagnosis                               0.567626      1.764075
cat__Chemotherapy_Yes                               0.442802      1.557063
cat__Cancer Type Detailed_Breast Invasive Mixed...  0.428440      1.534861
cat__Pam50 + Claudin-low subtype_claudin-low       -0.283947      0.752807
cat__ER Status_Positive                            -0.281611      0.754567
cat__Pam50 + Claudin-low subtype_Normal             0.270478      1.310591
cat__Cancer Type Detailed_Breast Angiosarcoma      -0.252690      0.776709
cat__HER2 Status_Positive                           0.223986      1.251053
cat__Pam50 + Claudin-low subtype_LumB               0.201937      1.223771
cat__Type of Breast Surgery_Mastectomy              0.180927      1.198327
num__Lymph nodes examined positive                  0.178981      1.195998
cat__Cellularity_Low                                0.159578      1.173016
num__missingindicator_Mutation Count               -0.117237      0.889375
num__Tumor Size                                     0.116009      1.123006
num__missingindicator_Lymph nodes examined posi...  0.114299      1.121088
cat__Radio Therapy_Yes                             -0.110987      0.894950
num__Neoplasm Histologic Grade                      0.106146      1.111984
cat__Cellularity_Missing                            0.091247      1.095540
cat__Pam50 + Claudin-low subtype_Her2               0.069704      1.072191
cat__Pam50 + Claudin-low subtype_NC                 0.069371      1.071834
num__missingindicator_Tumor Size                   -0.068197      0.934076
cat__ICD10_C50.912                                  0.043717      1.044687
num__Cohort                                         0.040791      1.041635
cat__Cellularity_Moderate                           0.038065      1.038798
num__missingindicator_Neoplasm Histologic Grade    -0.037682      0.963019
cat__PR Status_Positive                            -0.025730      0.974598
cat__Pam50 + Claudin-low subtype_LumA              -0.014449      0.985655
cat__Hormone Therapy_Yes                            0.013625      1.013718
num__Mutation Count                                -0.013054      0.987031
cat__Cancer Type Detailed_Invasive Breast Carci...  0.010995      1.011055
"""
