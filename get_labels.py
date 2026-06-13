import pyreadstat
import io
import sys

# Ensure UTF-8 output
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

sav_path = r"c:\Users\GC\Documents\카카오톡 받은 파일\2026 서울청년패널조사 청년논문 공모전_데이터\2026 서울청년패널조사 청년논문 공모전_데이터\공개용 데이터\2. SAV\5차 서울청년패널조사_횡단면_본조사_beta5.SAV"

_, meta = pyreadstat.read_sav(sav_path, metadataonly=True)

target_vars = ['p05j73', 'p05j67', 'p05l13', 'p05l17', 'p05eco']

for var in target_vars:
    label = meta.column_names_to_labels.get(var, "No label")
    val_labels = meta.variable_value_labels.get(var, {})
    print(f"\nVariable: {var} ({label})")
    print("Value Labels:")
    for val, val_lbl in val_labels.items():
        print(f"  {val}: {val_lbl}")
