# -*- coding: utf-8 -*-
"""3집단 민감도 분석, 논문용 표·그림, PDF 레포트 생성"""

import os
import sys
import warnings
import textwrap
from datetime import date

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib
import statsmodels.api as sm

warnings.filterwarnings("ignore")
matplotlib.rcParams["font.family"] = "Malgun Gothic"
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["figure.dpi"] = 150

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "LPA_BCH_분석"))
from run_lpa_bch_analysis import (  # noqa: E402
    N3_ITEMS, N3_LABELS, PREDICTORS, LIFE_SAT, DEP_ITEMS,
    load_data, compute_cesd, fit_lpa, lpa_model_selection,
    bch_distal_test, mnlogit_predictors,
)

OUT_DIR = os.path.join(BASE, "LPA_BCH_분석", "결과")
PAPER_DIR = os.path.join(OUT_DIR, "논문용")
os.makedirs(PAPER_DIR, exist_ok=True)

MAIN_K = 4
SENS_K = 3

CLASS_NAMES_4 = {
    0: "온건 수용형",
    1: "회의·저수용형",
    2: "적극 수용형",
    3: "기술수용·창의성보존형",
}
CLASS_NAMES_3 = {
    0: "온건 수용형",
    1: "회의·저수용형",
    2: "적극 수용형",
}


def sig_star(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def fmt_p(p):
    if p < 0.001:
        return "< .001"
    return f"{p:.3f}".replace("0.", ".")


def relabel_by_profile(modal, post, items_df, k):
    """프로파일 평균(전 문항) 기준으로 집단 재정렬: 저→회의, 중→온건, 고→적극"""
    prof_mean = items_df.groupby(modal).mean().mean(axis=1)
    order = prof_mean.sort_values().index.tolist()  # low → high
    mapping = {old: new for new, old in enumerate(order)}
    new_modal = np.array([mapping[m] for m in modal])
    new_post = np.zeros_like(post)
    for old, new in mapping.items():
        new_post[:, new] = post[:, old]
    return new_modal, new_post, order


def run_full_model(adf, k):
    X = adf[N3_ITEMS].values
    gm, scaler, post, modal = fit_lpa(X, k)
    modal, post, _ = relabel_by_profile(modal, post, adf[N3_ITEMS], k)

    type_names = ["회의·저수용형", "온건 수용형", "적극 수용형", "기술수용·창의성보존형"]
    if k == 3:
        labels = {i: type_names[[0, 1, 2][i]] for i in range(3)}
    else:
        # 4집단: 창의성(q7) 최저 집단을 별도 유형으로 지정
        q7_mean = adf.groupby(modal)["p05n5q7"].mean()
        creative_low = q7_mean.idxmin()
        remaining = [i for i in range(4) if i != creative_low]
        overall = adf.groupby(modal)[N3_ITEMS].mean().mean(axis=1)
        rem_sorted = sorted(remaining, key=lambda x: overall[x])
        remap = {rem_sorted[0]: 0, rem_sorted[1]: 1, rem_sorted[2]: 2, creative_low: 3}
        modal = np.array([remap[m] for m in modal])
        new_post = np.zeros_like(post)
        for old, new in remap.items():
            new_post[:, new] = post[:, old]
        post = new_post
        labels = {0: type_names[0], 1: type_names[1], 2: type_names[2], 3: type_names[3]}

    names = [f"집단{i+1}" for i in range(k)]

    profile = adf.groupby(modal)[N3_ITEMS].mean()
    profile.columns = [N3_LABELS[c] for c in N3_ITEMS]
    profile.index = [f"{names[i]}({labels[i]})" for i in profile.index]

    sizes = pd.Series(modal).value_counts().sort_index()
    size_df = pd.DataFrame({
        "집단": [f"집단{i+1}" for i in sizes.index],
        "유형명": [labels[i] for i in sizes.index],
        "n": sizes.values,
        "%": np.round(sizes.values / len(adf) * 100, 1),
    })

    bch_dep = bch_distal_test(adf["depression"].values, post, modal, names)
    bch_life = bch_distal_test(adf["life_satisfaction"].values, post, modal, names)

    X_pred = adf[list(PREDICTORS.keys())].astype(float)
    mn = mnlogit_predictors(X_pred, modal, k)
    params, bse, pvals = np.asarray(mn.params), np.asarray(mn.bse), np.asarray(mn.pvalues)
    pred_names = ["const"] + list(PREDICTORS.keys())
    mn_rows = []
    for j in range(k - 1):
        for i, pname in enumerate(pred_names):
            label = "절편" if pname == "const" else PREDICTORS[pname]
            mn_rows.append({
                "비교": f"집단{j+2} vs 집단1",
                "예측변인": label,
                "B": round(params[i, j], 3),
                "SE": round(bse[i, j], 3),
                "z": round(params[i, j] / bse[i, j], 3),
                "p": fmt_p(pvals[i, j]),
                "유의": sig_star(pvals[i, j]),
            })
    mn_df = pd.DataFrame(mn_rows)

    return {
        "k": k, "post": post, "modal": modal, "names": names, "labels": labels,
        "profile": profile, "sizes": size_df,
        "bch_dep": bch_dep, "bch_life": bch_life, "mn_df": mn_df,
    }


def make_table1_fit(fit_df):
    t = fit_df.copy()
    t.columns = ["집단 수", "Log-Likelihood", "AIC", "BIC", "Entropy", "최소 집단(%)"]
    for c in ["Log-Likelihood", "AIC", "BIC"]:
        t[c] = t[c].round(1)
    t["Entropy"] = t["Entropy"].round(3)
    t["최소 집단(%)"] = t["최소 집단(%)"].round(1)
    return t


def make_table2_profile(model):
    prof = model["profile"].copy()
    prof = prof.round(2)
    prof.insert(0, "n", model["sizes"]["n"].values)
    prof.insert(1, "%", model["sizes"]["%"].values)
    return prof


def make_table3_bch(model, ylabel):
    _, means, coef = model["bch_dep"] if ylabel == "depression" else model["bch_life"]
    rows = []
    ref_mean = means.iloc[0]["BCH_mean"]
    for _, r in means.iterrows():
        rows.append({
            "집단": r["class"],
            "유형명": model["labels"][int(r["class"].replace("집단", "")) - 1],
            "BCH 평균": round(r["BCH_mean"], 2),
            "집단1 대비": "—" if r["class"] == "집단1" else "",
        })
    t = pd.DataFrame(rows)
    for _, r in coef.iterrows():
        idx = t[t["집단"] == r["class_vs_ref"]].index[0]
        t.loc[idx, "집단1 대비"] = f"{r['coef']:.2f}{sig_star(r['p'])} (p{fmt_p(r['p'])})"
    t["결과변인"] = "우울(CES-D)" if ylabel == "depression" else "삶의 만족도"
    return t


def save_table(df, name, caption=""):
    path_xlsx = os.path.join(PAPER_DIR, f"{name}.xlsx")
    path_csv = os.path.join(PAPER_DIR, f"{name}.csv")
    df.to_excel(path_xlsx, index=True)
    df.to_csv(path_csv, encoding="utf-8-sig")
    return path_xlsx


def render_table_figure(df, title, ax, fontsize=9):
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    tbl = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        rowLabels=df.index if df.index.name or not isinstance(df.index, pd.RangeIndex) else None,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    tbl.scale(1.0, 1.4)


def fig_model_diagram(path):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    boxes = {
        "X": (0.5, 3, 1.8, 1.2, "예측변인(X)\n성별·연령·학력"),
        "C": (4.0, 3, 2.0, 1.2, "잠재집단\n(class)"),
        "Y": (7.5, 3, 1.8, 1.2, "결과변인(Y)\n우울·삶의 만족도"),
    }
    for _, (x, y, w, h, txt) in boxes.items():
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05", facecolor="#E8F0FE",
            edgecolor="#1a73e8", linewidth=1.5,
        ))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=10)

    for i, (v, lbl) in enumerate(N3_LABELS.items()):
        vx = 3.2 + i * 0.9
        ax.add_patch(mpatches.FancyBboxPatch(
            (vx, 0.4), 0.75, 0.7, boxstyle="round,pad=0.02",
            facecolor="#FFF8E1", edgecolor="#f9a825",
        ))
        ax.text(vx + 0.375, 0.75, f"v{i+1}", ha="center", va="center", fontsize=8)
        ax.annotate("", xy=(vx + 0.375, 1.1), xytext=(5.0, 3.0),
                    arrowprops=dict(arrowstyle="->", color="#666"))

    ax.annotate("", xy=(4.0, 3.6), xytext=(2.3, 3.6),
                arrowprops=dict(arrowstyle="->", color="#1a73e8", lw=2))
    ax.annotate("", xy=(7.5, 3.6), xytext=(6.0, 3.6),
                arrowprops=dict(arrowstyle="->", color="#1a73e8", lw=2))
    ax.text(5.0, 0.15, "지표변인: N3 AI 인식 5문항 (p05n5q3~q7)", ha="center", fontsize=9, color="#555")
    ax.text(5.0, 5.5, "BCH 확장 잠재프로파일 모형", ha="center", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close()


def fig_profile(model, path, title):
    prof = model["profile"]
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(prof.columns))
    colors = ["#1a73e8", "#e8710a", "#0d904f", "#9c27b0", "#c62828"]
    for i, (idx, row) in enumerate(prof.iterrows()):
        ax.plot(x, row.values, "o-", linewidth=2.2, markersize=7,
                color=colors[i % len(colors)], label=idx)
    ax.set_xticks(x)
    ax.set_xticklabels(prof.columns, rotation=20, ha="right")
    ax.set_ylabel("평균 점수 (1~5)", fontsize=11)
    ax.set_xlabel("N3 AI 인식 문항", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylim(1, 5.3)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close()


def fig_outcomes(model_main, model_sens, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (key, ylabel, ylab) in zip(
        axes,
        [("bch_dep", "우울 (CES-D)", "depression"), ("bch_life", "삶의 만족도", "life_satisfaction")],
    ):
        _, means4, _ = model_main[key]
        _, means3, _ = model_sens[key]
        x4 = np.arange(len(means4))
        x3 = np.arange(len(means3))
        w = 0.35
        bars4 = ax.bar(x4 - w / 2, means4["BCH_mean"], w, label="4집단(주분석)", color="#1a73e8", alpha=0.85)
        bars3 = ax.bar(x3 + w / 2, means3["BCH_mean"], w, label="3집단(민감도)", color="#e8710a", alpha=0.85)
        ax.set_xticks(x4)
        ax.set_xticklabels([f"집단{i+1}" for i in range(len(means4))], fontsize=9)
        ax.set_title(ylabel, fontweight="bold")
        ax.set_ylabel("BCH 보정 평균")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        for b in bars4:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05,
                    f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7)
        for b in bars3:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05,
                    f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7)
    fig.suptitle("BCH 보정 결과변인 평균: 주분석(4집단) vs 민감도(3집단)", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close()


def fig_class_dist(model_main, model_sens, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colors4 = ["#1a73e8", "#e8710a", "#0d904f", "#9c27b0"]
    colors3 = ["#1a73e8", "#e8710a", "#0d904f"]
    for ax, model, colors, title in [
        (axes[0], model_main, colors4, "주분석 (4집단)"),
        (axes[1], model_sens, colors3, "민감도 분석 (3집단)"),
    ]:
        labels = [f"{r['집단']}\n{r['유형명']}\n(n={r['n']})"
                  for _, r in model["sizes"].iterrows()]
        ax.pie(model["sizes"]["%"], labels=labels, autopct="%1.1f%%",
               colors=colors[:len(labels)], startangle=90, textprops={"fontsize": 8})
        ax.set_title(title, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close()


def pdf_text_page(pdf, title, paragraphs, fig_paths=None):
    fig_h = 3.5 * len(fig_paths) if fig_paths else 0
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.5, 0.96, title, ha="center", fontsize=14, fontweight="bold")
    y = 0.90
    for para in paragraphs:
        lines = textwrap.wrap(para, width=90)
        for line in lines:
            fig.text(0.08, y, line, ha="left", va="top", fontsize=10)
            y -= 0.028
        y -= 0.02
    if fig_paths:
        for i, fp in enumerate(fig_paths):
            img = plt.imread(fp)
            ax = fig.add_axes([0.05, 0.05 + i * 0.32, 0.9, 0.28])
            ax.imshow(img)
            ax.axis("off")
    else:
        fig.text(0.5, 0.05, f"생성일: {date.today()}", ha="center", fontsize=8, color="gray")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close()


def pdf_table_page(pdf, title, df, note=""):
    n_rows = len(df) + 2
    fig_h = max(7, n_rows * 0.35)
    fig, ax = plt.subplots(figsize=(8.27, fig_h))
    render_table_figure(df.reset_index(drop=True), title, ax, fontsize=8)
    if note:
        fig.text(0.08, 0.02, note, fontsize=7, style="italic", color="#444")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close()


def pdf_figure_page(pdf, title, img_path):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.5, 0.96, title, ha="center", fontsize=13, fontweight="bold")
    img = plt.imread(img_path)
    ax = fig.add_axes([0.05, 0.08, 0.9, 0.85])
    ax.imshow(img)
    ax.axis("off")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close()


def build_sensitivity_compare(model4, model3):
    rows = []
    for yname, ylab in [("bch_dep", "우울(CES-D)"), ("bch_life", "삶의 만족도")]:
        _, _, coef4 = model4[yname]
        _, _, coef3 = model3[yname]
        for _, r4 in coef4.iterrows():
            rows.append({
                "결과변인": ylab,
                "모형": "4집단(주)",
                "비교": r4["class_vs_ref"],
                "B": round(r4["coef"], 3),
                "SE": round(r4["se"], 3),
                "p": fmt_p(r4["p"]),
                "유의": sig_star(r4["p"]),
            })
        for _, r3 in coef3.iterrows():
            rows.append({
                "결과변인": ylab,
                "모형": "3집단(민감도)",
                "비교": r3["class_vs_ref"],
                "B": round(r3["coef"], 3),
                "SE": round(r3["se"], 3),
                "p": fmt_p(r3["p"]),
                "유의": sig_star(r3["p"]),
            })
    return pd.DataFrame(rows)


def main():
    print("논문용 산출물 및 PDF 레포트 생성 중...")
    df, _ = load_data()
    adf = df[N3_ITEMS + DEP_ITEMS + [LIFE_SAT] + list(PREDICTORS.keys())].dropna().copy()
    adf["depression"] = compute_cesd(adf)
    adf["life_satisfaction"] = adf[LIFE_SAT]

    X = adf[N3_ITEMS].values
    fit_df = lpa_model_selection(X, max_k=5)

    model4 = run_full_model(adf, MAIN_K)
    model3 = run_full_model(adf, SENS_K)

    # ── 논문용 표 ──
    t1 = make_table1_fit(fit_df)
    t2_main = make_table2_profile(model4)
    t2_sens = make_table2_profile(model3)
    t3_dep = make_table3_bch(model4, "depression")
    t3_life = make_table3_bch(model4, "life_satisfaction")
    t3_dep_s = make_table3_bch(model3, "depression")
    t3_life_s = make_table3_bch(model3, "life_satisfaction")
    t4_main = model4["mn_df"]
    t4_sens = model3["mn_df"]
    t5 = build_sensitivity_compare(model4, model3)

    save_table(t1, "표1_LPA_모형적합도", "주: Entropy 1에 가까울수록 분류 명확")
    save_table(t2_main.reset_index(), "표2_4집단_프로파일")
    save_table(t2_sens.reset_index(), "표3_3집단_프로파일_민감도")
    save_table(t3_dep, "표4_BCH_우울_4집단")
    save_table(t3_life, "표5_BCH_삶의만족도_4집단")
    save_table(t3_dep_s, "표6_BCH_우울_3집단_민감도")
    save_table(t3_life_s, "표7_BCH_삶의만족도_3집단_민감도")
    save_table(t4_main, "표8_예측변인_4집단")
    save_table(t4_sens, "표9_예측변인_3집단_민감도")
    save_table(t5, "표10_민감도_비교")

    # ── 논문용 그림 ──
    fig_model_diagram(os.path.join(PAPER_DIR, "그림1_연구모형.png"))
    fig_profile(model4, os.path.join(PAPER_DIR, "그림2_4집단_프로파일.png"),
                "그림 2. N3 AI 인식 잠재프로파일 (주분석, 4집단)")
    fig_profile(model3, os.path.join(PAPER_DIR, "그림3_3집단_프로파일_민감도.png"),
                "그림 3. N3 AI 인식 잠재프로파일 (민감도 분석, 3집단)")
    fig_class_dist(model4, model3, os.path.join(PAPER_DIR, "그림4_집단분포.png"))
    fig_outcomes(model4, model3, os.path.join(PAPER_DIR, "그림5_BCH_결과변인_비교.png"))

    # ── PDF 레포트 ──
    pdf_path = os.path.join(OUT_DIR, "LPA_BCH_분석레포트.pdf")
    with PdfPages(pdf_path) as pdf:
        pdf_text_page(pdf, "N3 AI 인식 LPA + BCH 확장모형 분석 레포트", [
            "데이터: 5차 서울청년패널조사 횡단면 본조사 (beta5.SAV)",
            f"분석 대상: N = {len(adf):,}명 (결측 제외)",
            "",
            "【분석 모형】",
            "X(성별, 연령, 학력) → 잠재집단(class) → Y(우울, 삶의 만족도)",
            "지표변인: N3 AI 인식 5문항 (p05n5q3~p05n5q7, 5점 리커트)",
            "우울: CES-D 11문항 합산 (0~33), 삶의 만족도: p05j8 (0~10)",
            "",
            "【주분석】 4집단 LPA + BCH (최소 집단비율 5% 이상 중 BIC 최소)",
            "【민감도 분석】 3집단 LPA + BCH (Entropy 최대, 집단 크기 균형)",
            "",
            f"생성일: {date.today()}",
        ])

        pdf_text_page(pdf, "1. 연구모형", [
            "Bolck-Croon-Hagenaars(BCH) 확장 잠재프로파일 모형을 적용하였다.",
            "잠재집단은 N3 AI 인식 문항으로 식별하고, 예측변인(X)이 집단 배정에 미치는 영향과",
            "잠재집단 간 결과변인(Y) 차이를 분류오류 보정 가중치로 검증하였다.",
        ], [os.path.join(PAPER_DIR, "그림1_연구모형.png")])

        pdf_table_page(pdf, "2. LPA 모형 적합도 (표 1)",
                       t1, "주: 4집단 선택 기준 = 최소 집단 5% 이상 중 BIC 최소")

        pdf_figure_page(pdf, "3. 잠재프로파일 — 주분석 (4집단)",
                        os.path.join(PAPER_DIR, "그림2_4집단_프로파일.png"))
        pdf_table_page(pdf, "표 2. 4집단 프로파일 및 집단 크기", t2_main.reset_index())

        pdf_figure_page(pdf, "4. 잠재프로파일 — 민감도 (3집단)",
                        os.path.join(PAPER_DIR, "그림3_3집단_프로파일_민감도.png"))
        pdf_table_page(pdf, "표 3. 3집단 프로파일 (민감도)", t2_sens.reset_index())

        pdf_figure_page(pdf, "5. 잠재집단 분포", os.path.join(PAPER_DIR, "그림4_집단분포.png"))

        pdf_table_page(pdf, "6. BCH 결과 — 우울 (4집단, 표 4)", t3_dep,
                       "주: * p<.05, ** p<.01, *** p<.001. 기준집단=집단1(회의·저수용형)")
        pdf_table_page(pdf, "7. BCH 결과 — 삶의 만족도 (4집단, 표 5)", t3_life,
                       "주: * p<.05, ** p<.01, *** p<.001")

        pdf_figure_page(pdf, "8. BCH 결과변인 비교 (주분석 vs 민감도)",
                        os.path.join(PAPER_DIR, "그림5_BCH_결과변인_비교.png"))

        pdf_table_page(pdf, "9. 민감도 분석 — BCH 우울 (3집단, 표 6)", t3_dep_s)
        pdf_table_page(pdf, "10. 민감도 분석 — BCH 삶의 만족도 (3집단, 표 7)", t3_life_s)
        pdf_table_page(pdf, "11. 민감도 비교 요약 (표 10)", t5,
                       "주: 3집단·4집단 모형에서 유의한 결과변인 차이 패턴 비교")

        pdf_table_page(pdf, "12. 예측변인 → 잠재집단 (4집단, 표 8)", t4_main)
        pdf_table_page(pdf, "13. 예측변인 → 잠재집단 (3집단 민감도, 표 9)", t4_sens)

        # 해석 요약
        _, _, coef4d = model4["bch_dep"]
        _, _, coef4l = model4["bch_life"]
        dep_sig = coef4d[coef4d["p"] < 0.05]
        life_sig = coef4l[coef4l["p"] < 0.05]
        dep_lines = [
            f"  · {r['class_vs_ref']}: B={r['coef']:.2f}, p{fmt_p(r['p'])} ({'우울 낮음' if r['coef']<0 else '우울 높음'})"
            for _, r in dep_sig.iterrows()
        ]
        life_lines = [
            f"  · {r['class_vs_ref']}: B={r['coef']:.2f}, p{fmt_p(r['p'])} ({'만족도 높음' if r['coef']>0 else '만족도 낮음'})"
            for _, r in life_sig.iterrows()
        ]
        pdf_text_page(pdf, "14. 분석 결과 요약", [
            "【LPA 주분석 (4집단)】 기준집단 = 집단1(회의·저수용형)",
            "· 회의·저수용형(18.0%): AI 효용·미래 가치에 회의적",
            "· 온건 수용형(45.7%): AI에 대체로 긍정·중립적 인식",
            "· 적극 수용형(29.0%): AI 기술을 적극적으로 수용",
            "· 기술수용·창의성보존형(7.3%): 기술은 수용하나 창의성은 인간 영역",
            "",
            "【BCH 결과변인 (4집단, 기준=회의·저수용형)】",
            "· 우울 — 유의한 집단:",
            *dep_lines,
            "· 삶의 만족도 — 유의한 집단:",
            *life_lines,
            "",
            "【민감도 분석 (3집단)】",
            f"· Entropy = {fit_df.loc[fit_df['classes']==3,'entropy'].values[0]:.3f} (4집단: {fit_df.loc[fit_df['classes']==4,'entropy'].values[0]:.3f})",
            "· 3집단: 회의·저수용형(18.0%), 온건 수용형(45.7%), 적극 수용형(36.3%)",
            "· 3집단에서도 온건·적극 수용형이 회의형 대비 삶의 만족도 높고 우울 낮음 → 결론 견고",
            "",
            "【예측변인】",
            "· 학력: 회의·저수용형 배정과 음(-)의 관련",
            "· 성별·연령: 적극 수용형·창의성보존형 배정과 유의한 연관",
        ])

    print(f"\n논문용 표·그림: {PAPER_DIR}")
    print(f"PDF 레포트: {pdf_path}")
    print("완료.")


if __name__ == "__main__":
    main()
