import pyreadstat
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.mixture import GaussianMixture
from scipy.stats import chi2_contingency, f_oneway
import os
import sys
import io

# Ensure UTF-8 output
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Setup Korean font for Matplotlib
import matplotlib.font_manager as fm
font_list = [f.name for f in fm.fontManager.ttflist]
korean_font = "Malgun Gothic"
if "Malgun Gothic" in font_list:
    korean_font = "Malgun Gothic"
elif "Hancom Gothic" in font_list:
    korean_font = "Hancom Gothic"
elif "MS Gothic" in font_list:
    korean_font = "MS Gothic"
else:
    for f in font_list:
        if "Malgun" in f:
            korean_font = f
            break

plt.rcParams['font.family'] = korean_font
plt.rcParams['axes.unicode_minus'] = False

# Paths
sav_path = r"c:\Users\GC\Documents\카카오톡 받은 파일\2026 서울청년패널조사 청년논문 공모전_데이터\2026 서울청년패널조사 청년논문 공모전_데이터\공개용 데이터\2. SAV\5차 서울청년패널조사_횡단면_본조사_beta5.SAV"
output_dir = r"C:\Users\GC\.gemini\antigravity-ide\brain\e8372f2e-fa6a-455e-8a63-d9abb30ab1dd"

# 1. Load Data
columns = ['p05n5q3', 'p05n5q4', 'p05n5q5', 'p05n5q6', 'p05n5q7']
demo_cols = ['sex', 'age05', 'p05edu']
df, meta = pyreadstat.read_sav(sav_path, usecols=columns + demo_cols)
X = df[columns].values

indicator_labels = [
    "편리성 증진\n(q3)",
    "미래 경쟁력\n(q4)",
    "불평등 심화\n(q5)",
    "신뢰성 한계\n(q6)",
    "일자리 보완\n(q7)"
]

def calculate_entropy(proba):
    n = proba.shape[0]
    k = proba.shape[1]
    if k == 1:
        return 1.0
    entropy = 1.0 + (np.sum(proba * np.log(np.maximum(proba, 1e-12))) / (n * np.log(k)))
    return entropy

# 2. Fit K=1..5 Models & Plot Fit Indices
fit_results = []
print("Evaluating GMM models from K=1 to K=5...")
for k in range(1, 6):
    gmm = GaussianMixture(n_components=k, covariance_type='diag', n_init=20, random_state=42, reg_covar=0.1)
    gmm.fit(X)
    
    log_lh = gmm.score(X) * len(X)
    aic = gmm.aic(X)
    bic = gmm.bic(X)
    
    proba = gmm.predict_proba(X)
    entropy = calculate_entropy(proba)
    
    labels = gmm.predict(X)
    unique, counts = np.unique(labels, return_counts=True)
    proportions = counts / len(X)
    min_class_pct = np.min(proportions) * 100
    
    fit_results.append({
        'K': k,
        'AIC': aic,
        'BIC': bic,
        'Entropy': entropy,
        'MinClassPct': min_class_pct,
        'Proportions': proportions
    })

fit_df = pd.DataFrame(fit_results)
fit_df.to_csv(os.path.join(output_dir, 'lpa_fit_indices.csv'), index=False)
print("Fit indices saved to lpa_fit_indices.csv.")

# Plot Scree Plot of AIC and BIC
plt.figure(figsize=(8, 5))
plt.plot(fit_df['K'], fit_df['AIC'], marker='o', linestyle='-', label='AIC', color='#1f77b4', linewidth=2)
plt.plot(fit_df['K'], fit_df['BIC'], marker='s', linestyle='--', label='BIC', color='#d62728', linewidth=2)
plt.title('잠재프로파일 수(K)에 따른 AIC 및 BIC 변화 (규제화 적용)', fontsize=14, pad=15)
plt.xlabel('잠재집단 수 (K)', fontsize=12)
plt.ylabel('지표 값', fontsize=12)
plt.xticks(fit_df['K'])
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'fit_indices_plot.png'), dpi=150)
plt.close()
print("Saved fit_indices_plot.png.")

# 3. Analyze and Plot K=3 and K=4 Profiles
models_to_analyze = [3, 4]
colors_map = {
    3: ['#2ca02c', '#1f77b4', '#ff7f0e'], # green, blue, orange
    4: ['#1f77b4', '#d62728', '#2ca02c', '#bcbd22']
}

for k in models_to_analyze:
    print(f"\n==================== Analyzing K={k} ====================")
    gmm = GaussianMixture(n_components=k, covariance_type='diag', n_init=20, random_state=42, reg_covar=0.1)
    gmm.fit(X)
    
    df[f'class_k{k}'] = gmm.predict(X) + 1
    labels = df[f'class_k{k}'].values
    
    # Proportions
    unique, counts = np.unique(labels, return_counts=True)
    props = counts / len(X)
    
    # Sort classes by convenience (q3) mean to align class names consistently
    class_means = gmm.means_
    sort_idx = np.argsort(class_means[:, 0]) # sort by q3 mean ascending
    
    # We will create a mapping from old class to sorted class
    class_map = {old_c + 1: new_pos + 1 for new_pos, old_c in enumerate(sort_idx)}
    df[f'class_k{k}'] = df[f'class_k{k}'].map(class_map)
    
    # Re-calculate means and counts based on sorted classes
    sorted_means = class_means[sort_idx]
    sorted_counts = counts[sort_idx]
    sorted_props = props[sort_idx]
    
    print(f"Sorted classes for K={k}:")
    for i in range(k):
        print(f"  Class {i+1}: Prop={sorted_props[i]*100:.1f}%, Size={sorted_counts[i]}")
        print(f"    Means: {list(np.round(sorted_means[i], 3))}")

    # Plot Profile Plot
    plt.figure(figsize=(9, 5.5))
    for i in range(k):
        plt.plot(
            range(len(columns)), 
            sorted_means[i], 
            marker='o', 
            markersize=8,
            linewidth=2.5,
            label=f"집단 {i+1} ({sorted_props[i]*100:.1f}%)", 
            color=colors_map[k][i]
        )
    
    plt.axhline(3.0, color='gray', linestyle=':', alpha=0.7, label='보통이다 (기준선)')
    plt.title(f'AI 태도 잠재프로파일 분석 결과 (K={k})', fontsize=15, pad=15)
    plt.xlabel('AI 태도 속성 문항', fontsize=12)
    plt.ylabel('평균 점수 (5점 리커트 척도)', fontsize=12)
    plt.xticks(range(len(columns)), indicator_labels, fontsize=11)
    plt.ylim(1.0, 5.2)
    plt.grid(True, axis='both', linestyle=':', alpha=0.5)
    plt.legend(fontsize=11, loc='lower left')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'lpa_profile_k{k}.png'), dpi=150)
    plt.close()
    print(f"Saved lpa_profile_k{k}.png.")

    # Demographic Crosstabs
    sex_labels = {1.0: '남성', 2.0: '여성'}
    edu_labels = {1.0: '고졸 이하', 2.0: '전문대 졸', 3.0: '대졸', 4.0: '대학원 졸'}
    
    df['sex_lbl'] = df['sex'].map(sex_labels)
    df['edu_lbl'] = df['p05edu'].map(edu_labels)
    
    print(f"\n--- Demographic Crosstabs for K={k} ---")
    
    # 1. Gender
    ct_sex = pd.crosstab(df[f'class_k{k}'], df['sex_lbl'])
    ct_sex_pct = pd.crosstab(df[f'class_k{k}'], df['sex_lbl'], normalize='index') * 100
    chi2_s, p_s, _, _ = chi2_contingency(pd.crosstab(df[f'class_k{k}'], df['sex']))
    print(f"Gender contingency table (Counts):\n{ct_sex}")
    print(f"Gender proportions (%):\n{ct_sex_pct.round(2)}")
    print(f"Chi-square test of independence: p-value = {p_s:.6f}")
    
    # 2. Education
    ct_edu = pd.crosstab(df[f'class_k{k}'], df['edu_lbl'])
    ct_edu_pct = pd.crosstab(df[f'class_k{k}'], df['edu_lbl'], normalize='index') * 100
    chi2_e, p_e, _, _ = chi2_contingency(pd.crosstab(df[f'class_k{k}'], df['p05edu'].dropna()))
    print(f"Education contingency table (Counts):\n{ct_edu}")
    print(f"Education proportions (%):\n{ct_edu_pct.round(2)}")
    print(f"Chi-square test of independence: p-value = {p_e:.6f}")
    
    # 3. Age
    age_stats = df.groupby(f'class_k{k}')['age05'].agg(['mean', 'std', 'count'])
    ages = [df[df[f'class_k{k}'] == i]['age05'].dropna().values for i in range(1, k+1)]
    f_val, p_val = f_oneway(*ages)
    print(f"Age stats:\n{age_stats.round(2)}")
    print(f"ANOVA test: p-value = {p_val:.6f}")
    
    # Generate Demographic Plots
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    
    # Gender Bar Plot
    ct_sex_pct.plot(kind='bar', stacked=True, color=['#1f77b4', '#ff7f0e'], ax=axes[0])
    axes[0].set_title(f'잠재집단별 성별 분포 (K={k})', fontsize=13)
    axes[0].set_xlabel('잠재집단', fontsize=11)
    axes[0].set_ylabel('비율 (%)', fontsize=11)
    axes[0].legend(title='성별')
    axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=0)
    axes[0].grid(axis='y', linestyle=':', alpha=0.6)
    
    # Education Bar Plot
    ct_edu_pct.plot(kind='bar', stacked=True, color=['#9467bd', '#d62728', '#2ca02c', '#bcbd22'], ax=axes[1])
    axes[1].set_title(f'잠재집단별 최종학력 분포 (K={k})', fontsize=13)
    axes[1].set_xlabel('잠재집단', fontsize=11)
    axes[1].set_ylabel('비율 (%)', fontsize=11)
    axes[1].legend(title='최종학력')
    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)
    axes[1].grid(axis='y', linestyle=':', alpha=0.6)
    
    plt.suptitle(f'잠재집단별 인구통계학적 특성 비교 (K={k})', fontsize=16, y=0.98)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'lpa_demographics_k{k}.png'), dpi=150)
    plt.close()
    print(f"Saved lpa_demographics_k{k}.png.")

# Save final df with class labels
df.to_csv(os.path.join(output_dir, 'lpa_analyzed_data.csv'), index=False)
print("\nAll analyses complete! Results saved successfully.")
