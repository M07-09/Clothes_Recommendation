"""
AI-Based Clothing Recommendation System
=======================================
Features (inputs):  Weather, Mood, Occasion
Target  (output):   Item_name  (+ the most common Color & Category for it)
Model:              Decision Tree Classifier (scikit-learn)

Usage:
    python clothing_recommender.py            # run demo + interactive mode
    python clothing_recommender.py --no-input # run demo only, no prompts
"""

import sys
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")  # render charts to files without needing a display
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Paths are resolved relative to this file, so the script runs from any
# working directory and on any machine.
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "clothing_dataset.csv"
IMAGES_DIR = BASE_DIR / "images"
IMAGES_DIR.mkdir(exist_ok=True)

FEATURES = ["Weather", "Mood", "Occasion"]
TARGET = "Item_name"
RANDOM_STATE = 42

# -------------------------------------------------------------
# 1) Load the dataset
# -------------------------------------------------------------
if not DATA_FILE.exists():
    raise SystemExit(
        f"Dataset not found: {DATA_FILE}\n"
        "Make sure 'clothing_dataset.csv' sits next to this script."
    )

df = pd.read_csv(DATA_FILE)
print("Dataset shape:", df.shape)
print(df.head(10), "\n")

X = df[FEATURES]
y = df[TARGET]

# The accepted values for each input, read from the data itself rather
# than hard-coded, so adding rows to the CSV updates the prompts too.
VALID_VALUES = {col: sorted(df[col].unique()) for col in FEATURES}

# -------------------------------------------------------------
# 2) Build the model pipeline
#    OneHotEncoder converts text categories -> numeric columns
# -------------------------------------------------------------
model = Pipeline(
    steps=[
        (
            "encoder",
            ColumnTransformer(
                [("onehot", OneHotEncoder(handle_unknown="ignore"), FEATURES)]
            ),
        ),
        ("classifier", DecisionTreeClassifier(random_state=RANDOM_STATE)),
    ]
)

# -------------------------------------------------------------
# 3) Train / test split and training
# -------------------------------------------------------------
# `stratify` keeps the class balance in both splits, but it requires at
# least 2 samples per class. Check first instead of crashing on new data.
min_class_count = y.value_counts().min()
stratify = y if min_class_count >= 2 else None
if stratify is None:
    print(
        f"Note: rarest item has only {min_class_count} sample(s); "
        "splitting without stratification."
    )

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=stratify
)

model.fit(X_train, y_train)

# -------------------------------------------------------------
# 4) Evaluation
# -------------------------------------------------------------
y_pred = model.predict(X_test)
print("Test accuracy:", round(accuracy_score(y_test, y_pred), 3))

# k-fold cross-validation cannot use more folds than the smallest class
# has samples, so cap it instead of emitting a warning and silently
# falling back.
n_splits = int(min(5, min_class_count))
if n_splits >= 2:
    cv_scores = cross_val_score(model, X, y, cv=n_splits)
    print(
        f"{n_splits}-fold cross-validation accuracy:",
        round(cv_scores.mean(), 3),
        f"(+/- {cv_scores.std():.3f})",
    )
else:
    print("Cross-validation skipped: not enough samples per class.")
print()

print(classification_report(y_test, y_pred, zero_division=0))

# Confusion matrix chart
labels = sorted(y.unique())
cm = confusion_matrix(y_test, y_pred, labels=labels)
plt.figure(figsize=(9, 7))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels,
    cbar=False,
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Test Set")
plt.tight_layout()
plt.savefig(IMAGES_DIR / "01_confusion_matrix.png")
plt.close()
print("Saved: images/01_confusion_matrix.png")

# Class distribution chart
plt.figure(figsize=(9, 5))
counts = y.value_counts()
sns.barplot(x=counts.index, y=counts.values, hue=counts.index, legend=False)
plt.xticks(rotation=45, ha="right")
plt.ylabel("Number of samples")
plt.title("Item Distribution in the Dataset")
plt.tight_layout()
plt.savefig(IMAGES_DIR / "02_class_distribution.png")
plt.close()
print("Saved: images/02_class_distribution.png\n")


# -------------------------------------------------------------
# 5) Recommendation function
#    Predicts the item, then looks up the most common
#    color / category for that item in the dataset.
# -------------------------------------------------------------
def recommend(weather: str, mood: str, occasion: str) -> str:
    sample = pd.DataFrame([[weather, mood, occasion]], columns=FEATURES)
    item = model.predict(sample)[0]
    rows = df[df[TARGET] == item]
    color = rows["Color"].mode()[0]
    category = rows["Item_category"].mode()[0]
    return f"{item}  (Color: {color}, Category: {category})"


def normalize(value: str, column: str) -> str:
    """Match user input to a known value for `column`, ignoring case.

    Returns the input unchanged when there is no match; OneHotEncoder is
    configured with handle_unknown="ignore", so an unknown value degrades
    gracefully instead of raising.
    """
    value = value.strip()
    for known in VALID_VALUES[column]:
        if value.lower() == known.lower():
            return known
    return value


def run_demo():
    print("=" * 60)
    print("Sample recommendations:")
    print("=" * 60)
    tests = [
        ("Cold", "Calm", "Walking"),
        ("Hot", "Energetic", "GYM"),
        ("Mild", "Confident", "Wedding"),
        ("Hot", "Energetic", "Football"),
        ("Mild", "Happy", "University"),
        ("Cold", "Confident", "Work"),
    ]
    for w, m, o in tests:
        print(
            f"Weather={w:<5} Mood={m:<10} Occasion={o:<11} ->  {recommend(w, m, o)}"
        )


def run_interactive():
    print("\nInteractive mode (press Enter with empty input to quit)")
    while True:
        try:
            w = input(f"Weather ({'/'.join(VALID_VALUES['Weather'])}): ")
            if not w.strip():
                break
            m = input(f"Mood ({'/'.join(VALID_VALUES['Mood'])}): ")
            o = input(f"Occasion ({'/'.join(VALID_VALUES['Occasion'])}): ")
        except EOFError:
            break

        w = normalize(w, "Weather")
        m = normalize(m, "Mood")
        o = normalize(o, "Occasion")
        print("Recommendation:", recommend(w, m, o), "\n")


# -------------------------------------------------------------
# 6) Entry point
# -------------------------------------------------------------
if __name__ == "__main__":
    run_demo()
    if "--no-input" not in sys.argv:
        run_interactive()
