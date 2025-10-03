import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt


df_autistic = pd.read_csv("features/autistic_features.csv")
df_non_autistic = pd.read_csv("features/non_autistic_features.csv")

df = pd.concat([df_autistic, df_non_autistic], ignore_index=True)

X = df.drop("label", axis=1)
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"[INFO] Training samples: {X_train.shape[0]}, Testing samples: {X_test.shape[0]}")
print(f"[INFO] Feature dimension: {X_train.shape[1]}")


model = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42,
    verbose=False  
)

print("\n[INFO] Training model...")
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"\n[RESULT] Accuracy: {accuracy*100:.2f}%")
print("\n[RESULT] Confusion Matrix:")
print(cm)

print("\n[RESULT] Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Non-Autistic", "Autistic"]))
print(f"\n[RESULT] Final Accuracy: {accuracy*100:.2f}%")



plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Non-Autistic', 'Autistic'],
            yticklabels=['Non-Autistic', 'Autistic'])
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()


joblib.dump(model, "autism_model.pkl")
print("\n[INFO] Model saved as 'autism_model.pkl'")
