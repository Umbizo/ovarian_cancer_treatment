"""
This algorithm creates a Machine Learning model to predict the mortality of a patient diagnosed with Breast Cancer.
Categorical Variables are one-hot encoded and missing values are imputed.
The model used is Random Forest.
The target variable is "Overall Survival Status", the model marks 1 as Deceased, 0 as Living.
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



X = pd.read_csv('X.csv')
y_df = pd.read_csv('y_mortality.csv')

#1 = Deceased, 0 = Living
y = (y_df["Overall Survival Status"] == "Deceased").astype(int)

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

#Creating the RF Model
#The parameters were chosen specifically based on another python file I used to find the parameters that yielded the best results
model = Pipeline([("prep", preprocess), 
                  ("rf", RandomForestClassifier(
                      n_estimators=1000,
                      min_samples_leaf=10,
                      class_weight="balanced",
                      n_jobs=-1,
                      random_state=42,
                      max_features=0.33
                      )),
])

#Splitting
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

#Cross validation AUC average on training set
print("CV AUC:", cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc").mean())

#Testing the model and getting AUC score on test set
model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]
print("Test AUC:", roc_auc_score(y_test, proba))

#Detailed classification report with precision, recall, f1, and support as well as accuracy, macro and weighted avg.
print(classification_report(y_test, model.predict(X_test)))


#Deriving Feature importance
names = model.named_steps["prep"].get_feature_names_out()
imp = pd.Series(model.named_steps["rf"].feature_importances_, index=names)
#print(imp.sort_values(ascending=False).head(15))

#Mapping each transformed column (one hot encoded) back to its original feature
def original_feature(name):
    if name.startswith("num__"):
        return name[len("num__"):]
    stripped = name[len("cat__"):]
    #The longest matching categorical column name wins
    matches = [c for c in cat_cols if stripped.startswith(c + "_")]
    return max(matches, key=len)

grouped = imp.groupby(original_feature).sum().sort_values(ascending=False)

#Although the sums of the weights is already arond 1, doing this guarantees it.
weights = grouped / grouped.sum()

#Dataframe conversion
weights_df = pd.DataFrame({
    "weight": weights,
    "percent": (weights * 100).round(2),
})
print(weights_df)

#Exporting weights in case
#weights_df.to_csv('mortality_feature_weights.csv')

#Exporting
#model.fit(X, y)  # optional: refit on all data before shipping
#joblib.dump(model, "breast_cancer_mortality_rf.joblib")

#Reloading the model and refitting it
#loaded = joblib.load("rf_breast_cancer_os.joblib")
#loaded.predict_proba(new_df)[:, 1]   # new_df needs the same columns as X


"""
Current output:

CV AUC: 0.7553753928968023
Test AUC: 0.7922234134351385
              precision    recall  f1-score   support

           0       0.67      0.68      0.68       167
           1       0.77      0.76      0.76       229

    accuracy                           0.73       396
   macro avg       0.72      0.72      0.72       396
weighted avg       0.73      0.73      0.73       396

                                  weight  percent
Age at Diagnosis                0.346543    34.65
Tumor Size                      0.116251    11.63
Cohort                          0.114092    11.41
Lymph nodes examined positive   0.075217     7.52
Pam50 + Claudin-low subtype     0.065760     6.58
Type of Breast Surgery          0.051503     5.15
Mutation Count                  0.049567     4.96
ICD10                           0.029601     2.96
Cellularity                     0.027062     2.71
Hormone Therapy                 0.022199     2.22
PR Status                       0.021099     2.11
Neoplasm Histologic Grade       0.019912     1.99
Radio Therapy                   0.015345     1.53
ER Status                       0.012355     1.24
Chemotherapy                    0.010012     1.00
Tumor Other Histologic Subtype  0.009283     0.93
Cancer Type Detailed            0.007180     0.72
HER2 Status                     0.007017     0.70
"""
