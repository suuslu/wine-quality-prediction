import pandas as pd

red = pd.read_csv("data/winequality-red.csv", sep=";")
white = pd.read_csv("data/winequality-white.csv", sep=";")

print("Red Wine Dataset:", red.shape)
print("White Wine Dataset:", white.shape)

print("\nRed Wine - First 5 Rows:")
print(red.head())

print("\nWhite Wine - First 5 Rows:")
print(white.head())

for name, df in [("Red Wine", red), ("White Wine", white)]:
    print(f"\n--- {name} ---")

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Rows:")
    print(df.duplicated().sum())

    print("\nQuality Distribution:")
    print(df["quality"].value_counts().sort_index())

    print("\nDescriptive Statistics:")
    print(df.describe())