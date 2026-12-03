import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

red = pd.read_csv("data/winequality-red.csv", sep=";")
white = pd.read_csv("data/winequality-white.csv", sep=";")

sns.set_theme(style="whitegrid")

for df, name, color in [
    (red, "Red", "#8B2635"),
    (white, "White", "#C4A052")
]:
    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x="quality",
        color=color,
        order=range(3, 10)
    )

    plt.title(f"Quality Score Distribution of {name} Wines")
    plt.xlabel("Quality Score")
    plt.ylabel("Number of Samples")

    plt.tight_layout()

    plt.savefig(
        f"results/figures/{name.lower()}_quality_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

print("Quality distribution figures saved successfully.")