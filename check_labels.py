import pandas as pd

df = pd.read_csv("datasets/phiusiil.csv")

for label, group in df.groupby("label"):
    print(f"\nLabel: {label}")
    print(group["URL"].head(5).to_string(index=False))