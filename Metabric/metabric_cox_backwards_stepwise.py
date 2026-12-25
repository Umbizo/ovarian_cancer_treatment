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


X_cox = pd.read_csv('Metabric/X.csv')
y_df = pd.read_csv('Metabric\y_mortality.csv')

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



# Penalty used DURING selection. AIC theory assumes an unpenalised fit, so 0.0 is the
# principled choice. If lifelines raises a ConvergenceError (rare categories such as
# "Breast Angiosarcoma" can cause separation), use a tiny value such as 0.001-0.01.
SELECTION_PENALIZER = 0.0
FINAL_PENALIZER = 0.1          # the ridge strength you already use for the final model

# ---------------------------------------------------------------- 1. data
prep = cox.named_steps["prep"]                      # already fitted on X_train only
feat_names = prep.get_feature_names_out()

Xt_train = pd.DataFrame(prep.transform(X_train), columns=feat_names, index=X_train.index)
Xt_test = pd.DataFrame(prep.transform(X_test), columns=feat_names, index=X_test.index)

train_df = Xt_train.copy()
train_df["time"] = y_train["time"]
train_df["event"] = y_train["event"].astype(int)


# ---------------------------------------------------------------- 2. group columns by variable
def source_variable(name):
    """Map 'num__Tumor Size', 'num__missingindicator_Tumor Size', 'cat__ER Status_Positive' -> original column."""
    for col in X_cox.columns:
        if name in (f"num__{col}", f"num__missingindicator_{col}") or name.startswith(f"cat__{col}_"):
            return col
    raise ValueError(f"Cannot map {name!r} to an original column")


groups = {}
for n in feat_names:
    groups.setdefault(source_variable(n), []).append(n)

print(f"{len(feat_names)} transformed columns -> {len(groups)} variables")


# ---------------------------------------------------------------- 3. AIC of a candidate model
def cox_aic(columns, k=2.0, penalizer=SELECTION_PENALIZER):
    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(train_df[columns + ["time", "event"]], duration_col="time", event_col="event")
    return -2.0 * cph.log_likelihood_ + k * len(cph.params_)


def columns_of(variables):
    return [c for v in variables for c in groups[v]]


# ---------------------------------------------------------------- 4. backward elimination
def backward_aic(k=2.0, trace=True):
    current = list(groups)                              # start from the full model
    cur_aic = cox_aic(columns_of(current), k)
    history = [("<full model>", cur_aic)]
    if trace:
        print(f"\nStart: AIC={cur_aic:.1f}  ({len(current)} variables)")

    while len(current) > 1:
        trials = {v: cox_aic(columns_of([x for x in current if x != v]), k) for v in current}

        if trace:                                       # same layout as R's stepAIC
            print(f"\n{'':<34}AIC")
            for v, a in sorted(trials.items(), key=lambda kv: kv[1]):
                print(f"- {v:<32}{a:8.1f}")
            print(f"  {'<none>':<32}{cur_aic:8.1f}")

        worst = min(trials, key=trials.get)             # removal that lowers AIC the most
        if trials[worst] >= cur_aic:                    # no removal improves AIC -> stop
            break
        current.remove(worst)
        cur_aic = trials[worst]
        history.append((f"- {worst}", cur_aic))
        if trace:
            print(f"\nStep: dropped '{worst}' -> AIC={cur_aic:.1f}")
    return current, history


n_events = int(train_df["event"].sum())
selected, history = backward_aic(k=2.0)                 # for BIC: backward_aic(k=np.log(n_events))

print("\nKept variables:", selected)
print("Dropped       :", [v for v in groups if v not in selected])


# ---------------------------------------------------------------- 5. refit + compare on the TEST set
def fit_and_score(variables, penalizer=FINAL_PENALIZER):
    cols = columns_of(variables)
    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(train_df[cols + ["time", "event"]], duration_col="time", event_col="event")
    risk_test = cph.predict_log_partial_hazard(Xt_test[cols]).to_numpy().ravel()
    c = concordance_index_censored(y_test["event"], y_test["time"], risk_test)[0]
    return cph, c


cph_full, c_full = fit_and_score(list(groups))
cph_sel, c_sel = fit_and_score(selected)
print(f"\nTest C-index  full model    : {c_full:.4f}  ({len(cph_full.params_)} coefficients)")
print(f"Test C-index  selected model: {c_sel:.4f}  ({len(cph_sel.params_)} coefficients)")

s = cph_sel.summary
res_sel = pd.DataFrame({"coef": s["coef"], "hazard_ratio": s["exp(coef)"], "p_value": s["p"]})
res_sel["abs_coef"] = res_sel["coef"].abs()
pd.set_option("display.width", 200, "display.max_columns", None)
print(res_sel.sort_values("abs_coef", ascending=False).round(4))

"""
Current output:


"""