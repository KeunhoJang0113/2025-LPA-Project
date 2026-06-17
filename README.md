# 2025 LPA Project — 서울청년패널조사 N3 AI 인식 분석

5차 서울청년패널조사 횡단면 데이터를 활용한 **잠재프로파일 분석(LPA)** 및 **BCH 확장모형** 분석 코드입니다.

## 분석 모형

```
X(성별, 연령, 학력) → 잠재집단(class) → Y(우울, 삶의 만족도)
지표변인: N3 AI 인식 5문항 (p05n5q3~p05n5q7)
```

## 폴더 구조

```
LPA_BCH_분석/
├── run_lpa_bch_analysis.py    # LPA + BCH 주분석
├── generate_paper_outputs.py  # 3집단 민감도, 논문용 표·그림, PDF 레포트
└── 결과/
    ├── LPA_BCH_분석레포트.pdf
    └── 논문용/                 # 표(Excel/CSV), 그림(PNG)
```

## 실행 방법

### 1. 패키지 설치

```bash
pip install -r requirements.txt
```

### 2. 데이터 준비

`공개용 데이터/2. SAV/5차 서울청년패널조사_횡단면_본조사_beta5.SAV` 파일을 동일 경로에 배치합니다.

### 3. 분석 실행

```bash
python LPA_BCH_분석/run_lpa_bch_analysis.py
python LPA_BCH_분석/generate_paper_outputs.py
```

## 주요 결과

- **주분석**: 4집단 LPA (회의·저수용 / 온건 수용 / 적극 수용 / 기술수용·창의성보존)
- **민감도**: 3집단 LPA
- **BCH**: 잠재집단 간 우울(CES-D)·삶의 만족도 차이 검증

자세한 결과는 `LPA_BCH_분석/결과/LPA_BCH_분석레포트.pdf`를 참고하세요.
