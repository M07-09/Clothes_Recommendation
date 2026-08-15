# 👕 Clothing Recommendation System

A machine learning recommender that suggests a clothing item based on **weather**,
**mood** and **occasion** — using a Decision Tree Classifier instead of hardcoded
`if/else` rules.

Built with Python, pandas and scikit-learn.

---

## 📌 Overview

Given a context like *"cold weather, confident mood, going to work"*, the model
predicts the most suitable item and looks up its most common colour and category.

The point of the project is that the mapping is **learned from data**, not written
by hand: adding rows to the CSV changes the recommendations without touching a
single line of logic.

---

## 📊 Dataset (`clothing_dataset.csv`)

A hand-built dataset of **66 outfit records**, 13 distinct items.

| Column | Role | Example |
|---|---|---|
| `Weather` | feature | Cold / Mild / Hot |
| `Mood` | feature | Calm / Happy / Energetic / Confident |
| `Occasion` | feature | Work / University / GYM / Walking / Wedding / Party / Football |
| `Item_name` | **target** | Heavy jacket, Suit, T-shirt, … |
| `Color` | lookup | Black, Navy, Ivory, … |
| `Item_category` | lookup | Jacket(Winter), Suit(all), … |
| `Serial_ID` | identifier | 1–66 |

---

## ⚙️ How it works

1. **Load** the CSV and split it into features (`Weather`, `Mood`, `Occasion`)
   and target (`Item_name`).
2. **Encode** the text categories with `OneHotEncoder` inside a scikit-learn
   `Pipeline`, so encoding and training are fitted together and cannot drift
   apart at prediction time.
3. **Train** a `DecisionTreeClassifier` on a stratified 75/25 split.
4. **Evaluate** with test accuracy, k-fold cross-validation, a per-class
   classification report and a confusion matrix.
5. **Recommend** — predict the item, then look up its most frequent colour and
   category in the dataset.

---

## 📈 Results

| Metric | Score |
|---|---|
| Test accuracy | **0.765** |
| 2-fold cross-validation | 0.682 (± 0.076) |

Per-class F1 is 1.00 for distinctive items (`Suit`, `Jeans`, `Pants`, `Shoes`,
`Sport Pants`, `Coat`) and drops for items that share the same context.

| | |
|---|---|
| ![Confusion matrix](images/01_confusion_matrix.png) | ![Class distribution](images/02_class_distribution.png) |
| Confusion matrix on the test set | Item distribution in the dataset |

### Why accuracy is capped around 0.76

This is a property of the problem, not a bug in the model.

A real outfit is **several items at once**, but each row stores only one. So the
same input maps to different valid labels — for example
`(Hot, Energetic, GYM)` appears with `Sport Pants`, `Shorts` **and** `Shoes`.
No single-label classifier can get all three right; it must pick one and be
marked wrong on the others.

The honest fix is **multi-label classification** (predict a full outfit), not a
bigger model. See *Limitations* below.

---

## 🚀 Run it

```bash
git clone https://github.com/M07-09/Clothes_Recommendation.git
cd Clothes_Recommendation
pip install -r requirements.txt
python clothing_recommender.py
```

The script trains the model, prints the evaluation, saves charts to `images/`,
shows six sample recommendations, then opens an interactive prompt.

To skip the prompt (useful for CI or a quick check):

```bash
python clothing_recommender.py --no-input
```

**Requirements:** Python 3.8+ — see [`requirements.txt`](requirements.txt).

### Sample output

```
Weather=Cold  Mood=Calm       Occasion=Walking     ->  Heavy jacket  (Color: Black, Category: Jacket(Winter))
Weather=Hot   Mood=Energetic  Occasion=GYM         ->  Sport Pants   (Color: Blue,  Category: Sport Pants(Summer))
Weather=Mild  Mood=Confident  Occasion=Wedding     ->  Suit          (Color: Ivory, Category: Suit(all))
Weather=Cold  Mood=Confident  Occasion=Work        ->  Coat          (Color: Black, Category: Coat(Winter))
```

---

## ⚠️ Limitations

- **Small dataset.** 66 rows and 13 classes; the rarest item (`Tracksuit`) has
  only 2 samples, which caps cross-validation at 2 folds.
- **Single-label framing.** As explained above, predicting one item per context
  cannot represent a complete outfit. Moving to multi-label output is the main
  next step.
- **Unknown inputs degrade quietly.** `OneHotEncoder(handle_unknown="ignore")`
  means an unrecognised word produces an all-zero vector rather than an error,
  so the model falls back to its default branch instead of crashing.

---

## 📂 Structure

```
Clothes_Recommendation/
├── clothing_recommender.py   # pipeline, evaluation, recommender
├── clothing_dataset.csv      # 66 outfit records
├── requirements.txt
├── images/                   # generated charts
├── LICENSE
└── README.md
```

---

## 📄 License

[MIT](LICENSE) — free to use, modify and share.
