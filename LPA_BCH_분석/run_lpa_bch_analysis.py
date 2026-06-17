# -*- coding: utf-8 -*-
"""
N3(AI 인식) 문항 기반 LPA + BCH 확장모형 분석
- 지표변인(v): N3 문항 p05n5q3~p05n5q7 (5점 리커트)
- 예측변인(X): 성별, 연령, 학력
- 결과변인(Y): 우울(CES-D 11), 삶의 만족도(p05j8)
"""

import os
import warnings
import numpy as np
import pandas as pd
import pyreadstat
import matplotlib.pyplot as plt
import matplotlib
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from scipy import stats
from scipy.special import logsumexp
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import MNLogit

matplotlib.rcParams["font.family"] = "Malgun Gothic"
matplotlib.rcParams["axes.unicode_minus"] = False
warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE, "공개용 데이터")
SAV_PATH = os.path.join(DATA_DIR, "2. SAV", "5차 서울청년패널조사_횡단면_본조사_beta5.SAV")
OUT_DIR = os.path.join(BASE, "LPA_BCH_분석", "결과")
os.makedirs(OUT_DIR, exist_ok=True)

# ── 변수 정의 ──────────────────────────────────────────────
N3_ITEMS = ["p05n5q3", "p05n5q4", "p05n5q5", "p05n5q6", "p05n5q7"]
N3_LABELS = {
    "p05n5q3": "삶의 편리·풍요",
    "p05n5q4": "미래 중요 기술",
    "p05n5q5": "사회격차 심화",
    "p05n5q6": "인간창작 신뢰",
    "p05n5q7": "창의성 인간영역",
}
DEP_ITEMS = [f"p05j{i}" for i in range(51, 62)]
DEP_REVERSE = ["p05j54"]  # 긍정 문항(역채점)
LIFE_SAT = "p05j8"
PREDICTORS = {"sex": "성별", "age05": "연령", "p05edu": "학력"}


def load_data():
    df, meta = pyreadstat.read_sav(SAV_PATH)
    return df, meta


def compute_cesd(df):
    """CES-D 11문항 합산 (1-4 → 0-3, 긍정문항 역채점)"""
    dep = df[DEP_ITEMS].copy()
    for col in DEP_ITEMS:
        dep[col] = dep[col].map({1: 0, 2: 1, 3: 2, 4: 3})
    for col in DEP_REVERSE:
        dep[col] = 3 - dep[col]
    return dep.sum(axis=1)


def compute_entropy(post_probs):
    """정규화 엔트로피 (1=완벽 분류)"""
    eps = 1e-12
    ent = -np.sum(post_probs * np.log(post_probs + eps), axis=1)
    max_ent = np.log(post_probs.shape[1])
    return 1 - np.mean(ent / max_ent)


def fit_lpa(X, n_classes, n_init=20, random_state=42):
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    best = None
    best_bic = np.inf
    for seed in range(n_init):
        gm = GaussianMixture(
            n_components=n_classes,
            covariance_type="tied",
            random_state=random_state + seed,
            n_init=1,
            max_iter=500,
        )
        gm.fit(Xs)
        bic = gm.bic(Xs)
        if bic < best_bic:
            best_bic = bic
            best = gm
    post = best.predict_proba(Xs)
    labels = best.predict(Xs)
    return best, scaler, post, labels


def lpa_model_selection(X, max_k=5):
    n = len(X)
    rows = []
    for k in range(2, max_k + 1):
        gm, scaler, post, labels = fit_lpa(X, k)
        Xs = scaler.transform(X)
        ll = gm.score(Xs) * n
        npar = k * X.shape[1] + k - 1 + X.shape[1] * (X.shape[1] + 1) // 2  # tied covariance
        aic = -2 * ll + 2 * npar
        bic = -2 * ll + npar * np.log(n)
        ent = compute_entropy(post)
        rows.append(
            {
                "classes": k,
                "log_likelihood": ll,
                "AIC": aic,
                "BIC": bic,
                "entropy": ent,
                "min_class_pct": min(np.bincount(labels) / n * 100),
            }
        )
    return pd.DataFrame(rows)


def bch_weights(post_probs, modal_class):
    """BCH 보정 가중치 (Bolck, Croon & Hagenaars, 2004)"""
    n, k = post_probs.shape
    w = np.zeros(n)
    for i in range(n):
        c = modal_class[i]
        w[i] = 1.0 / post_probs[i, c] if post_probs[i, c] > 1e-6 else 0
    return w


def bch_distal_test(y, post_probs, modal_class, class_names):
    """BCH 가중 OLS: 잠재집단 간 결과변인(Y) 차이 검증"""
    k = post_probs.shape[1]
    w = bch_weights(post_probs, modal_class)
    ref = 0
    dummies = np.column_stack(
        [np.where(modal_class == j, 1, 0) for j in range(1, k)]
    )
    X = sm.add_constant(dummies)
    model = sm.WLS(y, X, weights=w)
    res = model.fit(cov_type="HC0")
    means = []
    for j in range(k):
        means.append({"class": class_names[j], "BCH_mean": np.average(y[modal_class == j], weights=w[modal_class == j])})
    coef_table = pd.DataFrame(
        {
            "class_vs_ref": [class_names[j] for j in range(1, k)],
            "coef": res.params[1:],
            "se": res.bse[1:],
            "z": res.tvalues[1:],
            "p": res.pvalues[1:],
        }
    )
    return res, pd.DataFrame(means), coef_table


def mnlogit_predictors(X_pred, modal_class, n_classes):
    """X → 잠재집단 다항 로지스틱 (예측변인 효과)"""
    y = modal_class
    X = sm.add_constant(X_pred)
    model = MNLogit(y, X)
    res = model.fit(disp=0, maxiter=200)
    return res


def profile_plot(df, items, labels, class_col, out_path):
    profiles = df.groupby(class_col)[items].mean()
    profiles.columns = [labels[c] for c in items]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(items))
    for cls in profiles.index:
        ax.plot(x, profiles.loc[cls], marker="o", linewidth=2, label=f"집단 {cls+1}")
    ax.set_xticks(x)
    ax.set_xticklabels(profiles.columns, rotation=15, ha="right")
    ax.set_ylabel("평균 점수 (1-5)")
    ax.set_title("N3 AI 인식 잠재프로파일")
    ax.legend()
    ax.set_ylim(1, 5)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    print("=" * 60)
    print("N3 기반 LPA + BCH 확장모형 분석")
    print("=" * 60)

    df, meta = load_data()
    analysis_vars = N3_ITEMS + DEP_ITEMS + [LIFE_SAT] + list(PREDICTORS.keys())
    adf = df[analysis_vars].dropna().copy()
    print(f"\n분석 대상: N={len(adf)} (결측 제외)")

    # ── 1. LPA 모형 적합도 비교 ──
    X_lpa = adf[N3_ITEMS].values
    fit_df = lpa_model_selection(X_lpa, max_k=5)
    fit_df.to_csv(os.path.join(OUT_DIR, "lpa_fit_indices.csv"), index=False, encoding="utf-8-sig")
    print("\n[1] LPA 모형 적합도")
    print(fit_df.to_string(index=False))

    best_row = fit_df[fit_df["min_class_pct"] >= 5.0]
    if best_row.empty:
        best_row = fit_df
    best_k = int(best_row.loc[best_row["BIC"].idxmin(), "classes"])
    print(f"\n→ 선택 집단 수: {best_k} (최소 집단비율 5% 이상 중 BIC 최소)")

    gm, scaler, post_probs, modal = fit_lpa(X_lpa, best_k)
    adf = adf.copy()
    adf["latent_class"] = modal
    adf["class_label"] = adf["latent_class"].map(lambda x: f"집단{x+1}")

    for k in range(best_k):
        adf[f"post_c{k+1}"] = post_probs[:, k]

    # ── 2. 프로파일 ──
    profile = adf.groupby("latent_class")[N3_ITEMS].agg(["mean", "std", "count"])
    profile.to_csv(os.path.join(OUT_DIR, "lpa_profiles.csv"), encoding="utf-8-sig")

    class_sizes = adf["latent_class"].value_counts().sort_index()
    size_df = pd.DataFrame(
        {"class": [f"집단{i+1}" for i in class_sizes.index], "n": class_sizes.values, "pct": class_sizes.values / len(adf) * 100}
    )
    size_df.to_csv(os.path.join(OUT_DIR, "lpa_class_sizes.csv"), index=False, encoding="utf-8-sig")
    print("\n[2] 잠재집단 분포")
    print(size_df.to_string(index=False))

    profile_plot(
        adf, N3_ITEMS, N3_LABELS, "latent_class",
        os.path.join(OUT_DIR, "lpa_profile_plot.png"),
    )

    # ── 3. 결과변인 산출 ──
    adf["depression"] = compute_cesd(adf)
    adf["life_satisfaction"] = adf[LIFE_SAT]

    # ── 4. BCH: 잠재집단 → Y (우울, 삶의 만족도) ──
    class_names = [f"집단{i+1}" for i in range(best_k)]
    bch_results = {}

    print("\n[3] BCH 모형: 잠재집단 → 결과변인(Y)")
    for yname, ylabel in [("depression", "우울(CES-D)"), ("life_satisfaction", "삶의 만족도")]:
        res, means, coef = bch_distal_test(
            adf[yname].values, post_probs, modal, class_names
        )
        means["outcome"] = ylabel
        coef["outcome"] = ylabel
        bch_results[yname] = {"model": res, "means": means, "coef": coef}
        means.to_csv(
            os.path.join(OUT_DIR, f"bch_means_{yname}.csv"),
            index=False, encoding="utf-8-sig",
        )
        coef.to_csv(
            os.path.join(OUT_DIR, f"bch_test_{yname}.csv"),
            index=False, encoding="utf-8-sig",
        )
        print(f"\n  ▶ {ylabel}")
        print("  BCH 보정 평균:")
        print(means[["class", "BCH_mean"]].to_string(index=False))
        print("  집단 간 차이 (기준=집단1):")
        print(coef.to_string(index=False))

    # ── 5. BCH 확장: X → 잠재집단 ──
    print("\n[4] BCH 확장모형: 예측변인(X) → 잠재집단")
    X_pred = adf[list(PREDICTORS.keys())].astype(float)
    mn_res = mnlogit_predictors(X_pred, modal, best_k)
    pred_names = ["const"] + list(PREDICTORS.keys())
    rows = []
    params = np.asarray(mn_res.params)  # shape: (n_predictors, n_classes-1)
    bse = np.asarray(mn_res.bse)
    tvals = np.asarray(mn_res.tvalues)
    pvals = np.asarray(mn_res.pvalues)
    for j in range(best_k - 1):
        for i, pname in enumerate(pred_names):
            label = "절편" if pname == "const" else PREDICTORS[pname]
            rows.append(
                {
                    "comparison": f"집단{j+2} vs 집단1",
                    "predictor": label,
                    "coef": params[i, j],
                    "se": bse[i, j],
                    "z": tvals[i, j],
                    "p": pvals[i, j],
                }
            )
    mn_df = pd.DataFrame(rows)
    mn_df.to_csv(os.path.join(OUT_DIR, "bch_predictors_X_to_class.csv"), index=False, encoding="utf-8-sig")
    print(mn_df.to_string(index=False))

    # ── 6. 저장 ──
    adf.to_csv(os.path.join(OUT_DIR, "lpa_analyzed_data.csv"), index=False, encoding="utf-8-sig")

    # ── 7. 요약 보고서 ──
    report = []
    report.append("# N3 AI 인식 LPA + BCH 확장모형 분석 결과\n")
    report.append("## 분석 모형\n")
    report.append("```")
    report.append("X(성별, 연령, 학력) → [잠재집단 class] → Y(우울, 삶의 만족도)")
    report.append("지표변인: N3 AI 인식 5문항 (p05n5q3~q7)")
    report.append("```\n")
    report.append(f"## 표본\n- 분석 대상: N={len(adf)}\n")
    report.append("## LPA 모형 적합도\n")
    report.append(fit_df.to_markdown(index=False))
    report.append(f"\n**BIC 기준 최적 집단 수: {best_k}**\n")
    report.append("## 잠재집단 분포\n")
    report.append(size_df.to_markdown(index=False))
    report.append("\n## BCH 결과변인 비교\n")
    for yname, ylabel in [("depression", "우울(CES-D)"), ("life_satisfaction", "삶의 만족도")]:
        report.append(f"### {ylabel}\n")
        report.append(bch_results[yname]["means"].to_markdown(index=False))
        report.append("\n**집단 간 차이 검정 (BCH, 기준=집단1)**\n")
        report.append(bch_results[yname]["coef"].to_markdown(index=False))
        report.append("\n")
    report.append("## 예측변인(X) → 잠재집단\n")
    report.append(mn_df.to_markdown(index=False))

    with open(os.path.join(OUT_DIR, "analysis_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(report))

    print(f"\n결과 저장: {OUT_DIR}")
    print("완료.")


if __name__ == "__main__":
    main()
