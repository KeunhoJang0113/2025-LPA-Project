import pyreadstat
import pandas as pd
import numpy as np
from sklearn.mixture import GaussianMixture
from scipy.stats import chi2_contingency, f_oneway
import io
import sys

# Ensure UTF-8 output
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Paths
sav_path = r"c:\Users\GC\Documents\카카오톡 받은 파일\2026 서울청년패널조사 청년논문 공모전_데이터\2026 서울청년패널조사 청년논문 공모전_데이터\공개용 데이터\2. SAV\5차 서울청년패널조사_횡단면_본조사_beta5.SAV"

print("Loading data...")
# Read all required columns including candidate dependent variables
lpa_cols = ['p05n5q3', 'p05n5q4', 'p05n5q5', 'p05n5q6', 'p05n5q7']
demo_cols = ['sex', 'age05', 'p05edu']
life_cols = [
    'p05j8',   # 삶의 만족도
    'p05j9',   # 만족도_생활수준
    'p05j10',  # 만족도_건강
    'p05j11',  # 만족도_삶에서 성취한 것
    'p05j12',  # 만족도_가족관계
    'p05j13',  # 만족도_개인적인 관계
    'p05j14',  # 만족도_안전
    'p05j18',  # 만족도_지역사회 환경의 질
    'p05j19',  # 만족도_지역사회 전반
    'p05j20',  # 만족도_하는 일
    'p05j21',  # 만족도_경제적 수준
    'p05j73',  # 미래 전망
]
depress_cols = ['p05j51', 'p05j52', 'p05j53', 'p05j54', 'p05j55', 'p05j56', 'p05j57', 'p05j58', 'p05j59', 'p05j60', 'p05j61'] # 우울 문항들
job_cols = [
    'p05eco',   # 경제활동상태
    'p05d13',   # 주된 일자리 전반적 만족도
    'p05dt6',   # 주된 일자리 월평균 근로소득(만원)
    'p05g10',   # 개인 월평균 총소득(만원)
    'p05d35_1', # 이직 및 창업 의향
]
ai_work_cols = [
    'p05n5q8',  # AI기술_현재 직무 수행에 필수
    'p05n5q9',  # AI기술_미래 일자리에 중요한 경쟁력
    'p05n5q10', # AI기술_역량 발전을 통한 이직이나 전직 고려 의향
    'p05n5q11', # AI기술_활용 시 이직·창업 기회 확대
]
fair_cols = [
    'p05j65', # 공정성_노력에 따른 대가 제공
    'p05j66', # 공정성_부모 지위보다 내 노력 중요
    'p05j67', # 공정성_청년세대의 사회경제적 기회
    'p05j68', # 공정성_청년에 충분한 관심과 지원
    'p05j69', # 공정성_청년세대가 살만한 나라
]
policy_cols = [
    'p05k3q2',    # 서울시 청년정책 전반적 평가
    'p05k4q7',    # 청년이 성인으로 자립하는 과정에서 서울시 청년정책의 충분성_일자리
    'p05k4q8',    # 충분성_주거
    'p05k4q9',    # 충분성_복지·생활·금융
    'p05k4q10',   # 충분성_출산·양육
    'p05k4q12_1', # 서울시 청년정책에서 필요한 지원(1순위)
    'p05k4q15_1', # 청년세대 문제에 대응하기 위해 필요한 서울시 정책지원(1순위)
]
marriage_cols = [
    'p05l13', # 결혼 의향
    'p05l17', # 자녀 계획 유무
]

all_cols = list(set(lpa_cols + demo_cols + life_cols + depress_cols + job_cols + ai_work_cols + fair_cols + policy_cols + marriage_cols))
df, meta = pyreadstat.read_sav(sav_path, usecols=all_cols)
col_to_label = dict(zip(meta.column_names, meta.column_labels))

# 2. Run GMM LPA & create class labels (identical to original analysis)
X = df[lpa_cols].values

# K=3 GMM
gmm3 = GaussianMixture(n_components=3, covariance_type='diag', n_init=20, random_state=42, reg_covar=0.1)
gmm3.fit(X)
df['class_k3'] = gmm3.predict(X) + 1
# Sort class labels by p05n5q3 (convenience) mean ascending
class_means3 = gmm3.means_
sort_idx3 = np.argsort(class_means3[:, 0])
class_map3 = {old_c + 1: new_pos + 1 for new_pos, old_c in enumerate(sort_idx3)}
df['class_k3'] = df['class_k3'].map(class_map3)

# K=4 GMM
gmm4 = GaussianMixture(n_components=4, covariance_type='diag', n_init=20, random_state=42, reg_covar=0.1)
gmm4.fit(X)
df['class_k4'] = gmm4.predict(X) + 1
# Sort class labels by p05n5q3 (convenience) mean ascending
class_means4 = gmm4.means_
sort_idx4 = np.argsort(class_means4[:, 0])
class_map4 = {old_c + 1: new_pos + 1 for new_pos, old_c in enumerate(sort_idx4)}
df['class_k4'] = df['class_k4'].map(class_map4)

# Create depression scale: p05j52, p05j57 are positive feelings, need to reverse (5 - val)
# Let's verify value range for depression. Most are 4-point or 5-point scale.
# Let's inspect value range of p05j51 first
print("Depression scale items range:")
print(df[depress_cols].describe().loc[['min', 'max']])

# Let's write a general function to perform ANOVA on continuous variables
def test_continuous(var_name, var_label):
    print(f"\n--- ANOVA: {var_label} ({var_name}) ---")
    for k_val in [3, 4]:
        group_col = f'class_k{k_val}'
        temp = df[[group_col, var_name]].dropna()
        groups = [temp[temp[group_col] == i][var_name].values for i in range(1, k_val + 1)]
        f_val, p_val = f_oneway(*groups)
        
        means = temp.groupby(group_col)[var_name].mean()
        counts = temp.groupby(group_col)[var_name].count()
        print(f"  [K={k_val}] p-value: {p_val:.6f} (F={f_val:.3f})")
        for i in range(1, k_val + 1):
            print(f"    Group {i}: Mean = {means.get(i, np.nan):.3f} (n={counts.get(i, 0)})")

# Let's write a general function to perform Chi-Square test on categorical variables
def test_categorical(var_name, var_label):
    print(f"\n--- Chi-Square: {var_label} ({var_name}) ---")
    for k_val in [3, 4]:
        group_col = f'class_k{k_val}'
        temp = df[[group_col, var_name]].dropna()
        
        contingency_table = pd.crosstab(temp[group_col], temp[var_name])
        # Only run if table is not empty and has valid dimensions
        if contingency_table.size > 0:
            chi2, p_val, dof, expected = chi2_contingency(contingency_table)
            print(f"  [K={k_val}] p-value: {p_val:.6f} (Chi2={chi2:.3f})")
            # Print row percentages
            row_pcts = contingency_table.div(contingency_table.sum(axis=1), axis=0) * 100
            print("    Proportions (% by group):")
            print(row_pcts.round(1))

# 3. Perform Tests
print("\n=== Testing AI-related Job & Career Variables ===")
for col in ai_work_cols:
    test_continuous(col, col_to_label[col])

print("\n=== Testing Life Satisfaction & Future Outlook ===")
test_continuous('p05j8', '삶의 만족도')
test_continuous('p05j21', '만족도_경제적 수준')
test_continuous('p05j73', '미래 전망')

print("\n=== Testing Depression Items ===")
# Let's look at average of depression items (with reverse coding for p05j52, p05j57 if they are on 1-4 scale)
# Let's check value labels of p05j51
val_labels = meta.variable_value_labels.get('p05j51', {})
print(f"Value labels for depression (p05j51): {val_labels}")

# Reverse code p05j52 and p05j57: 1->4, 2->3, 3->2, 4->1 if they are 1-4 scale
df['p05j52_rev'] = 5 - df['p05j52']
df['p05j57_rev'] = 5 - df['p05j57']
depress_score_cols = ['p05j51', 'p05j52_rev', 'p05j53', 'p05j54', 'p05j55', 'p05j56', 'p05j57_rev', 'p05j58', 'p05j59', 'p05j60', 'p05j61']
df['depression_score'] = df[depress_score_cols].mean(axis=1)
test_continuous('depression_score', '우울 복합 점수(평균)')

print("\n=== Testing Economic & Work Status ===")
test_continuous('p05dt6', '주된 일자리 월평균 근로소득(만원)')
test_continuous('p05g10', '개인 월평균 총소득(만원)')
test_continuous('p05d13', '주된 일자리 전반적 만족도')
test_categorical('p05d35_1', '이직 및 창업 의향')
test_categorical('p05eco', '경제활동상태')

print("\n=== Testing Social Fairness Attitudes ===")
for col in fair_cols:
    test_continuous(col, col_to_label[col])

print("\n=== Testing Policy Evaluation & Demands ===")
test_continuous('p05k3q2', '서울시 청년정책 전반적 평가')
test_continuous('p05k4q7', '서울시 청년정책 충분성_일자리')
test_continuous('p05k4q9', '서울시 청년정책 충분성_복지·생활·금융')

# Necessary policy support details
val_labels_policy = meta.variable_value_labels.get('p05k4q12_1', {})
print(f"Value labels for necessary policy support (p05k4q12_1):")
for k, v in list(val_labels_policy.items())[:15]:
    print(f"  {k}: {v}")

test_categorical('p05k4q12_1', '서울시 청년정책에서 필요한 지원(1순위)')

print("\n=== Testing Marriage and Childbirth ===")
test_categorical('p05l13', '결혼 의향')
test_categorical('p05l17', '자녀 계획 유무')
