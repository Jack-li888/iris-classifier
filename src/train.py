# import necessary libraries + load the dataset
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import os
import datetime
import pandas as pd

# Load the iris dataset first, it is what we will use
iris = load_iris() # loading the file
X, y = iris.data, iris.target # labelling the data and target

print("Feature names:", iris.feature_names) 
print("Target names:", iris.target_names)
print("X shape:", X.shape, "| y shape:", y.shape)

# Train/test split (keep class balance with stratify)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.4, # 20% of samples for testing
    random_state=42, # reproducibility
    stratify=y # keeps the class ratiors the same in both sets
)

print("Train shapes:", X_train.shape, y_train.shape)
print("Test shapes:", X_test.shape, y_test.shape)

# Create the model / train a simple decision tree
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# predict on the test set
y_pred = model.predict(X_test)

# evaluate the model and the accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Test accuracy: {accuracy:.3f}")

# confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)
plt.xlabel("Predicted")
plt.ylabel("True")          
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

# classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

#save results with timestamp to outputs folder
timestamp = datetime.datetime.now().strftime("%H-%M_%d-%m-%Y")
out_dir = os.path.join("outputs", timestamp)
os.makedirs(out_dir, exist_ok=True)

#turning it into a csv file
report = classification_report(
    y_test, y_pred, target_names=iris.target_names, output_dict=True
)
df_report = pd.DataFrame(report).transpose()
df_report["accuracy_overall"] = accuracy
csv_path = os.path.join(out_dir, "results.csv")
df_report.to_csv(csv_path)

print(f"\nResults saved to {csv_path}")

# saving confusion matrix as an image
plt.figure()
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.tight_layout()

img_path = os.path.join(out_dir, "confusion_matrix.png")
plt.savefig(img_path)
print(f"Confusion matrix image saved to {img_path}")