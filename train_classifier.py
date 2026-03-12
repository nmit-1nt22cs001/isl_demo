#train_classifier.py

import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ===== Load dataset =====
with open('data.pickle', 'rb') as f:
    data_dict = pickle.load(f)

data = np.asarray(data_dict['data'])
labels = np.asarray(data_dict['labels'])

print("✅ Dataset loaded")
print("Data shape:", data.shape)
print("Labels:", np.unique(labels))

# ===== Train-test split =====
x_train, x_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, stratify=labels, random_state=42
)

# ===== Train Random Forest Model =====
model = RandomForestClassifier(
    n_estimators=300,     # More trees = better accuracy
    random_state=42,
    n_jobs=-1
)

model.fit(x_train, y_train)
print("✅ Model training completed")

# ===== Evaluate =====
y_pred = model.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n✅ Accuracy: {accuracy * 100:.2f}%")
print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred))

# ===== Save trained model =====
with open('model.p', 'wb') as f:
    pickle.dump({'model': model}, f)

print("\n💾 Model saved as 'model.p'")

# ===== Confusion Matrix =====
cm = confusion_matrix(y_test, y_pred, labels=np.unique(labels))

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=np.unique(labels),
            yticklabels=np.unique(labels))
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()
