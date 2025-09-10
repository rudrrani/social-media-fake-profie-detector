import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier
import seaborn as sns

# 1. Load dataset
data = pd.read_csv("fusers.csv")

print("Dataset shape:", data.shape)
print("Columns:", data.columns)

# 2. Features (X) and Target (y)
X = data[['fav_number', 'statuses_count', 'followers_count', 
          'friends_count', 'favourites_count', 'listed_count']]
y = data['dataset']   # target column (Fake / Genuine)

# 3. Split into Train and Test (with stratify)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)


# 4. Train Model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# 5. Predictions
y_pred = model.predict(X_test)

# 6. Evaluation
print("\nModel Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 7. Plot Confusion Matrix
plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap="Blues", xticklabels=model.classes_, yticklabels=model.classes_)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# 8. Extra: Count Genuine vs Fake
plt.figure(figsize=(6,4))
sns.countplot(x=y, palette="Set2")
plt.title("Distribution of Genuine vs Fake Profiles")
plt.show()

print("Unique labels in dataset column:", data['dataset'].unique())
