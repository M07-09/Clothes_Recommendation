# Clothes_Recommendation 

An interactive Python application that uses a Machine Learning model (Decision Tree Classifier) to suggest suitable clothing items based on user preferences such as Color, Weather, Mood, and Occasion.

---

## 🎯 Project Goal & Overview

The main goal of this project is to create a lightweight recommendation system that maps contextual user inputs (e.g., a cold day, confident mood, university setting) to the most appropriate outfit stored in a database.

Rather than relying on hardcoded `if/else` rules, the system learns patterns from a structured dataset (`clothes_data.xlsx`) and uses machine learning classification to predict the best match (`Serial_ID` + `Item Category`).

---

## 💡 How It Works

1. **Dataset Loading**: Reads the clothing database from `clothes_data.xlsx`.
2. **Data Preprocessing**: Cleans strings (removing whitespace and standardizing cases) and converts textual features into numerical vectors using `LabelEncoder`.
3. **Model Training**: Trains a `DecisionTreeClassifier` on four primary features:
   - Color
   - Weather
   - Mood
   - Occasion
4. **Interactive Prediction**: Prompts the user in the terminal for their current status and predicts the recommended item.
5. **Dynamic Vocabulary Handling**: If a user enters a new descriptor not originally present in the Excel file, the script updates the label encoder on the fly instead of throwing a runtime error.

---

## 🛠️ Requirements & Setup

### Prerequisites
- Python 3.8 or higher
- Required Python packages: `pandas`, `numpy`, `scikit-learn`, `openpyxl`

### Installation
Install the necessary dependencies using pip:

```bash
pip install pandas numpy scikit-learn openpyxl
