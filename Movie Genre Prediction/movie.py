import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix

# Step 1: Load your dataset
df = pd.read_csv(r"C:\Users\kalep\codeclause\Movie Genre Prediction\movie_genre_classification_final.csv")  # Replace with your filename

# Step 2: Drop missing values in important columns
df.dropna(subset=['Description', 'Genre'], inplace=True)

# Step 3: Features and Target
X = df['Description']
y = df['Genre']

# Step 4: Encode genre labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Step 5: Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Step 6: Build and train the model
model = make_pipeline(TfidfVectorizer(), MultinomialNB())
model.fit(X_train, y_train)

# Step 7: Evaluate the model
y_pred = model.predict(X_test)

# Step 8: Print classification report
print("Classification Report:\n")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))


# 🔹 Plot 2: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

# Optional: Predict a new description
new_plot = ["A group of superheroes must unite to save the world."]
predicted_genre = label_encoder.inverse_transform(model.predict(new_plot))
print("Predicted Genre for new plot:", predicted_genre[0])
