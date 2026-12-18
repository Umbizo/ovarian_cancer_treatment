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
from lifelines import CoxPHFitter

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
I am also including the p-value, which tells you whether a variable's effect on risk is likely real or just random noise.
A small p-value like under 0.05 means the variable likely makes a difference in the risk. 
A higher p-value (>0.05) means there's not enough evidence to determine whether or not the feature makes a difference or is just noise.
"""

names = cox.named_steps["prep"].get_feature_names_out()
Xt = cox.named_steps["prep"].transform(X_train)
df = pd.DataFrame(Xt, columns=names, index=X_train.index)

df["time"] = y_train["time"]
df["event"] = y_train["event"].astype(int)

cph = CoxPHFitter(penalizer=0.1)
cph.fit(df, duration_col="time", event_col="event")
s = cph.summary

res = pd.DataFrame({
    "coef": s["coef"],
    "hazard_ratio": s["exp(coef)"],
    "p_value": s["p"],
})

#I'm also adding a column that ranks the feature strength regardless of its direction
res["abs_coef"] = res["coef"].abs()
res = res.sort_values("abs_coef", ascending=False)

pd.set_option("display.width", 200, "display.max_columns", None)
print(res.round(4))


"""
Current output:

Test C-index: 0.6591666513229364
                                                      coef  hazard_ratio  p_value  abs_coef
covariate                                                                                  
cat__Cancer Type Detailed_Metaplastic Breast Ca...  1.5625        4.7708   0.0397    1.5625
cat__Type of Breast Surgery_Missing                 0.6273        1.8726   0.0393    0.6273
cat__ICD10_C50.919                                  0.5126        1.6697   0.0001    0.5126
cat__Cancer Type Detailed_Breast Angiosarcoma      -0.4869        0.6145   0.8513    0.4869
num__Age at Diagnosis                               0.4263        1.5315   0.0000    0.4263
cat__Cancer Type Detailed_Invasive Breast Carci... -0.3645        0.6946   0.1937    0.3645
cat__Pam50 + Claudin-low subtype_claudin-low       -0.2795        0.7561   0.0221    0.2795
cat__Chemotherapy_Yes                               0.2693        1.3091   0.0060    0.2693
cat__HER2 Status_Positive                           0.1774        1.1941   0.0930    0.1774
cat__Type of Breast Surgery_Mastectomy              0.1751        1.1914   0.0198    0.1751
num__Lymph nodes examined positive                  0.1708        1.1863   0.0000    0.1708
cat__ER Status_Positive                            -0.1696        0.8440   0.0974    0.1696
cat__Pam50 + Claudin-low subtype_Normal             0.1347        1.1442   0.3284    0.1347
cat__Cancer Type Detailed_Breast Invasive Mixed... -0.1326        0.8758   0.6910    0.1326
cat__Cancer Type Detailed_Breast Invasive Lobul...  0.1276        1.1361   0.4218    0.1276
cat__Cellularity_Low                                0.1217        1.1294   0.2596    0.1217
cat__Pam50 + Claudin-low subtype_LumB               0.1215        1.1292   0.2274    0.1215
num__Tumor Size                                     0.1192        1.1266   0.0000    0.1192
cat__Cancer Type Detailed_Breast Mixed Ductal a...  0.1002        1.1054   0.4936    0.1002
cat__Radio Therapy_Yes                             -0.0992        0.9056   0.1872    0.0992
cat__Pam50 + Claudin-low subtype_LumA              -0.0910        0.9130   0.3561    0.0910
num__Neoplasm Histologic Grade                      0.0880        1.0920   0.0145    0.0880
cat__Pam50 + Claudin-low subtype_Her2               0.0734        1.0762   0.5282    0.0734
cat__Cancer Type Detailed_Breast Invasive Ducta...  0.0714        1.0740   0.5816    0.0714
cat__PR Status_Positive                            -0.0574        0.9443   0.4223    0.0574
num__missingindicator_Mutation Count               -0.0528        0.9485   0.2568    0.0528
num__missingindicator_Tumor Size                   -0.0458        0.9552   0.1770    0.0458
num__missingindicator_Lymph nodes examined posi...  0.0447        1.0458   0.3329    0.0447
num__Cohort                                         0.0353        1.0359   0.3071    0.0353
cat__Hormone Therapy_Yes                            0.0345        1.0351   0.6280    0.0345
cat__ICD10_C50.912                                  0.0337        1.0343   0.5962    0.0337
num__missingindicator_Neoplasm Histologic Grade    -0.0302        0.9702   0.3334    0.0302
cat__Pam50 + Claudin-low subtype_NC                 0.0300        1.0305   0.9504    0.0300
cat__Cellularity_Missing                            0.0218        1.0221   0.9098    0.0218
cat__Cellularity_Moderate                           0.0194        1.0196   0.7707    0.0194
num__Mutation Count                                -0.0142        0.9859   0.6387    0.0142
"""