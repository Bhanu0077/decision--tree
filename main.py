import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1️⃣ Load Dataset
df = pd.read_csv("decision-tree\data.csv")

print("✅ Data Loaded Successfully!")
print("📏 Shape:", df.shape)
print(df.head(), "\n")

# 2️⃣ Handle Missing Values (if any)
df = df.dropna()

# 3️⃣ Encode Categorical Columns
le = LabelEncoder()
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col])

# 4️⃣ Split Data into Features (X) and Target (y)
X = df.drop("Drug", axis=1)  # Replace "Drug" if your target column is named differently
y = df["Drug"]

# 5️⃣ Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6️⃣ Create & Train Decision Tree Model
model = DecisionTreeClassifier(
    criterion='entropy',  # you can also try 'gini'
    max_depth=5,
    random_state=42
)
model.fit(X_train, y_train)

# 7️⃣ Predictions
y_pred = model.predict(X_test)

# 8️⃣ Evaluate Model
print("🎯 Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\n📈 Classification Report:\n", classification_report(y_test, y_pred))

# 9️⃣ Confusion Matrix Heatmap
plt.figure(figsize=(6, 4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, cmap="Blues", fmt="d")
plt.title("Confusion Matrix Heatmap")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# 🔟 Feature Importance Plot
importances = pd.Series(model.feature_importances_, index=X.columns)
plt.figure(figsize=(8, 5))
importances.sort_values(ascending=True).plot.barh(color="teal")
plt.title("Feature Importance - Decision Tree")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.show()

# 1️⃣1️⃣ Visualize the Decision Tree
plt.figure(figsize=(16, 10))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=[str(i) for i in np.unique(y)],
    filled=True,
    rounded=True,
    fontsize=9
)
plt.title("Decision Tree Structure")
plt.show()
