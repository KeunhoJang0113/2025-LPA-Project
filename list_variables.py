import pyreadstat
import pandas as pd
import io
import sys

# Ensure UTF-8 output
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

sav_path = r"c:\Users\GC\Documents\카카오톡 받은 파일\2026 서울청년패널조사 청년논문 공모전_데이터\2026 서울청년패널조사 청년논문 공모전_데이터\공개용 데이터\2. SAV\5차 서울청년패널조사_횡단면_본조사_beta5.SAV"

print("Reading SPSS file metadata...")
_, meta = pyreadstat.read_sav(sav_path, metadataonly=True)

print(f"Total variables: {len(meta.column_names)}")

# Create a DataFrame of variables and labels
var_df = pd.DataFrame({
    'col_name': meta.column_names,
    'col_label': [meta.column_labels[i] for i in range(len(meta.column_names))]
})

# Display first 100 columns and save to a text file for complete inspection
var_df.to_csv("variables_list.txt", sep="\t", index=False, encoding="utf-8")
print("Saved variables list to variables_list.txt.")

# Print summary of categories/sections of columns if visible
# Let's search for keywords
keywords = ["일자리", "직업", "소득", "우울", "만족도", "신뢰", "고립", "스트레스", "결혼", "출산", "정책", "역량", "디지털", "인공지능", "생활비", "부채"]
for kw in keywords:
    matches = var_df[var_df['col_label'].str.contains(kw, case=False, na=False)]
    print(f"\nKeyword '{kw}': {len(matches)} matches")
    if len(matches) > 0:
        print(matches.head(10).to_string(index=False))
