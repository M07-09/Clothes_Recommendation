import os
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

# Name of your Excel file
file_name = "clothes_data.xlsx"

# 1. Load the dataset from the Excel file
try:
    if os.path.exists(file_name):
        df = pd.read_excel(file_name)
        print(f"📖 Loaded your dataset successfully from '{file_name}'")
    else:
        print(
            f"❌ Error: The file '{file_name}' was not found. Please place it in the same folder."
        )
        exit()
except Exception as e:
    print(f"Error loading file: {e}")
    exit()

# 2. Preprocessing (Converting text features to numerical data)
# These are the input features the AI will learn from
features = ["Color", "Weather", "Mood", "Occasion"]
encoders = {}
X = pd.DataFrame()

for col in features:
    encoders[col] = LabelEncoder()
    # Clean text from spaces and convert to numbers
    X[col] = encoders[col].fit_transform(df[col].astype(str).str.strip().str.title())

# The target output: Combine Serial_ID and Item_category for clear presentation
# The AI will predict values like: "33 - Sport Pants(Summer)"
df["Target_Output"] = (
    df["Serial_ID"].astype(str) + " - " + df["Item_category"].astype(str).str.strip()
)
y = df["Target_Output"]

# 3. Create and train the Machine Learning model (Decision Tree Classifier)
model = DecisionTreeClassifier()
model.fit(X, y)
print("🤖 AI Model Trained Successfully with Serial_ID awareness!")
print("-------------------------------------------------------------------\n")


# 4. Helper function to handle user inputs and new unseen words safely
def get_encoded_input(prompt, col_name):
    user_val = input(prompt).strip().title()
    # If the user enters a word that wasn't in Excel, we add it to the encoder dynamically
    if user_val not in encoders[col_name].classes_:
        classes = list(encoders[col_name].classes_)
        classes.append(user_val)
        encoders[col_name].classes_ = np.array(classes)
    return encoders[col_name].transform([user_val])[0]


# 5. User Input and AI Prediction Interface
print("--- Enter Details for AI Clothing Recommendation ---")
try:
    c = get_encoded_input(
        "Preferred Color? (e.g., Black, Blue, Ivory, White, Navy): ", "Color"
    )
    w = get_encoded_input("Weather? (e.g., Cold, Hot, Mild): ", "Weather")
    m = get_encoded_input(
        "Mood? (e.g., Calm, Energetic, Happy, Confident): ", "Mood"
    )
    o = get_encoded_input(
        "Occasion? (e.g., Walking, University, GYM, Wedding, Football): ",
        "Occasion",
    )

    # Perform the AI prediction
    new_case = [[c, w, m, o]]
    prediction = model.predict(new_case)

    print("\n💡 AI Recommendation Result:")
    print(f"🤖 The AI recommends item ID and category: -> {prediction[0]} <-")

except Exception as e:
    print(f"An error occurred during prediction: {e}")
    