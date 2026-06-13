import pyreadstat
import pandas as pd
import numpy as np
from sklearn.mixture import GaussianMixture
import scipy.stats as stats
import io
import sys

# Ensure UTF-8 output
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Paths
sav_path = r"c:\Users\GC\Documents\카카오톡 받은 파일\2026 서울청년패널조사 청년논문 공모전_데이터\2026 서울청년패널조사 청년논문 공모전_데이터\공개용 데이터\2. SAV\5차 서울청년패널조사_횡단면_본조사_beta5.SAV"

print("Loading data for regression analysis...")
lpa_cols = ['p05n5q3', 'p05n5q4', 'p05n5q5', 'p05n5q6', 'p05n5q7']
demo_cols = ['sex', 'age05', 'p05edu']
life_cols = ['p05j8', 'p05j21', 'p05j73']
depress_cols = ['p05j51', 'p05j52', 'p05j53', 'p05j54', 'p05j55', 'p05j56', 'p05j57', 'p05j58', 'p05j59', 'p05j60', 'p05j61']
income_col = ['p05g10'] # 개인 월평균 총소득(만원)

all_cols = list(set(lpa_cols + demo_cols + life_cols + depress_cols + income_col))
df, meta = pyreadstat.read_sav(sav_path, usecols=all_cols)

# 1. Re-create GMM LPA Class Labels
X = df[lpa_cols].values
# K=3 GMM
gmm3 = GaussianMixture(n_components=3, covariance_type='diag', n_init=20, random_state=42, reg_covar=0.1)
gmm3.fit(X)
df['class_k3'] = gmm3.predict(X) + 1
sort_idx3 = np.argsort(gmm3.means_[:, 0])
class_map3 = {old_c + 1: new_pos + 1 for new_pos, old_c in enumerate(sort_idx3)}
df['class_k3'] = df['class_k3'].map(class_map3)

# K=4 GMM
gmm4 = GaussianMixture(n_components=4, covariance_type='diag', n_init=20, random_state=42, reg_covar=0.1)
gmm4.fit(X)
df['class_k4'] = gmm4.predict(X) + 1
sort_idx4 = np.argsort(gmm4.means_[:, 0])
class_map4 = {old_c + 1: new_pos + 1 for new_pos, old_c in enumerate(sort_idx4)}
df['class_k4'] = df['class_k4'].map(class_map4)

# 2. Data Preprocessing
# Reverse code positive depression items (p05j52, p05j57)
df['p05j52_rev'] = 5 - df['p05j52']
df['p05j57_rev'] = 5 - df['p05j57']
depress_score_cols = ['p05j51', 'p05j52_rev', 'p05j53', 'p05j54', 'p05j55', 'p05j56', 'p05j57_rev', 'p05j58', 'p05j59', 'p05j60', 'p05j61']
df['depression_score'] = df[depress_score_cols].mean(axis=1)

# Control variables prep
# sex: 1.0 = 남성, 2.0 = 여성 -> female dummy (1 = 여성, 0 = 남성)
df['female'] = (df['sex'] == 2.0).astype(float)
# age: age05 (continuous)
df['age'] = df['age05']
# education (p05edu): 1.0=고졸이하, 2.0=전문대졸, 3.0=대졸, 4.0=대학원졸
# Create dummy columns relative to "고졸이하" (1.0)
df['edu_2'] = (df['p05edu'] == 2.0).astype(float)
df['edu_3'] = (df['p05edu'] == 3.0).astype(float)
df['edu_4'] = (df['p05edu'] == 4.0).astype(float)
# income (p05g10): log(income + 1) to reduce skewness, or just standard income. Let's use personal total income directly (만원).
df['income'] = df['p05g10'].fillna(0) # impute missing income with 0 or drop them. Let's drop missing values of income.
df = df.dropna(subset=['p05g10', 'p05edu', 'age05', 'sex'])

# LPA Class Dummy Creation
# K=3 (Reference: Class 1 - AI 유보/회의형)
df['k3_class2'] = (df['class_k3'] == 2).astype(float)
df['k3_class3'] = (df['class_k3'] == 3).astype(float)

# K=4 (Reference: Class 1 - AI 유보/회의형)
df['k4_class2'] = (df['class_k4'] == 2).astype(float)
df['k4_class3'] = (df['class_k4'] == 3).astype(float) # 비판적 AI 낙관형
df['k4_class4'] = (df['class_k4'] == 4).astype(float) # 순응적 AI 낙관형

# OLS Regression Function (using basic numpy/scipy to avoid statsmodels dependencies if not present)
def run_ols(Y_col, X_cols, df):
    # Filter non-nulls for selected columns
    data = df[[Y_col] + X_cols].dropna()
    Y = data[Y_col].values
    X = data[X_cols].values
    # Add intercept
    X = np.column_stack([np.ones(len(X)), X])
    
    # Solve OLS
    beta = np.linalg.inv(X.T @ X) @ X.T @ Y
    
    # Stats
    residuals = Y - X @ beta
    df_resid = len(Y) - X.shape[1]
    s2 = np.sum(residuals**2) / df_resid
    cov_beta = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diagonal(cov_beta))
    
    t_stats = beta / se
    p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), df_resid))
    
    # Model Fit
    y_mean = np.mean(Y)
    ss_tot = np.sum((Y - y_mean)**2)
    ss_res = np.sum(residuals**2)
    r2 = 1 - (ss_res / ss_tot)
    adj_r2 = 1 - ((ss_res / df_resid) / (ss_tot / (len(Y) - 1)))
    
    f_stat = ((ss_tot - ss_res) / (X.shape[1] - 1)) / (ss_res / df_resid)
    f_p = 1 - stats.f.cdf(f_stat, X.shape[1] - 1, df_resid)
    
    # Format result table
    features = ['Intercept'] + X_cols
    results = []
    for i, feat in enumerate(features):
        results.append({
            'Variable': feat,
            'Coef': beta[i],
            'SE': se[i],
            't-value': t_stats[i],
            'p-value': p_values[i]
        })
    results_df = pd.DataFrame(results)
    
    print(f"\n==========================================")
    print(f"Dependent Variable: {Y_col}")
    print(f"Observations: {len(Y)}")
    print(f"R-squared: {r2:.4f} | Adj R-squared: {adj_r2:.4f}")
    print(f"F-statistic: {f_stat:.4f} (p-value: {f_p:.6f})")
    print(f"------------------------------------------")
    print(results_df.to_string(index=False, formatters={
        'Coef': '{:,.4f}'.format,
        'SE': '{:,.4f}'.format,
        't-value': '{:,.3f}'.format,
        'p-value': '{:,.6f}'.format
    }))
    print(f"==========================================\n")

# Run Regressions
controls = ['female', 'age', 'edu_2', 'edu_3', 'edu_4', 'income']

print("--- REGRESSION MODEL A: K=3 LPA on DEPRESSION ---")
run_ols('depression_score', ['k3_class2', 'k3_class3'] + controls, df)

print("--- REGRESSION MODEL B: K=3 LPA on LIFE SATISFACTION ---")
run_ols('p05j8', ['k3_class2', 'k3_class3'] + controls, df)

print("--- REGRESSION MODEL C: K=4 LPA on DEPRESSION ---")
run_ols('depression_score', ['k4_class2', 'k4_class3', 'k4_class4'] + controls, df)

print("--- REGRESSION MODEL D: K=4 LPA on LIFE SATISFACTION ---")
run_ols('p05j8', ['k4_class2', 'k4_class3', 'k4_class4'] + controls, df)
