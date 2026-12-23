"""
Correlation Matrix to verify redundant variables. Entirely vibecoded.
"""

import numpy as np, pandas as pd, scipy.stats as ss
import seaborn as sns, matplotlib.pyplot as plt

X = pd.read_csv('Metabric/X_full.csv')

def cramers_v(x, y):                      # categorical vs categorical
    ct = pd.crosstab(x, y)
    chi2 = ss.chi2_contingency(ct, correction=False)[0]
    n = ct.values.sum()
    phi2 = chi2 / n
    r, k = ct.shape
    phi2c = max(0, phi2 - (k-1)*(r-1)/(n-1))          # bias correction
    rc, kc = r-(r-1)**2/(n-1), k-(k-1)**2/(n-1)
    return np.sqrt(phi2c / min(kc-1, rc-1))

def corr_ratio(cat, num):                 # categorical vs numerical (eta)
    df = pd.DataFrame({"c": cat, "n": num}).dropna()
    groups = df.groupby("c")["n"]
    ss_between = (groups.count() * (groups.mean() - df["n"].mean())**2).sum()
    ss_total = ((df["n"] - df["n"].mean())**2).sum()
    return np.sqrt(ss_between / ss_total) if ss_total else 0.0

def assoc_matrix(X):
    cats = X.select_dtypes(include=["object", "category", "bool"]).columns
    cols = X.columns
    M = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for i, a in enumerate(cols):
        for b in cols[i+1:]:
            if a in cats and b in cats:   v = cramers_v(X[a], X[b])
            elif a in cats:               v = corr_ratio(X[a], X[b])
            elif b in cats:               v = corr_ratio(X[b], X[a])
            else:                         v = X[a].corr(X[b])   # Pearson
            M.loc[a, b] = M.loc[b, a] = v
    return M

M = assoc_matrix(X)
sns.heatmap(M, annot=False, cmap="coolwarm", vmin=-1, vmax=1)
plt.tight_layout()
plt.show()
