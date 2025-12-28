# src/fix_rs_csv.py
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent  # folder AIkesehatan
src_path = BASE_DIR / "data" / "rumah_sakit.csv"
out_path = BASE_DIR / "data" / "rumah_sakit_clean.csv"

lines = src_path.read_text(encoding="utf-8").splitlines()

fixed = []
for i, line in enumerate(lines):
    if i == 0:
        # header biarkan
        fixed.append(line.lstrip("\ufeff"))
        continue

    s = line.strip()

    # kalau baris dibungkus quote penuh, buang quote luarnya
    if s.startswith('"') and s.endswith('"'):
        s = s[1:-1]

    # ubah "" jadi " (karena sebelumnya di-double)
    s = s.replace('""', '"')

    fixed.append(s)

out_path.write_text("\n".join(fixed), encoding="utf-8")
print("DONE ->", out_path)

# test read
df = pd.read_csv(out_path)
print(df.head())
print(df.columns)
print(df.isna().sum())
