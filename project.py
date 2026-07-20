import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

import tkinter as tk
from tkinter import messagebox


data = pd.read_csv("seeds_dataset.csv", sep="\t", header=None)

print("First 5 rows:")
print(data.head())

print("\nDataset Shape:")
print(data.shape)



print("\nMissing Values Check:")
print(data.isnull().sum())


data = pd.read_csv("seeds_dataset.csv", sep="\t", header=None)



data.columns = [
    "Area",
    "Perimeter",
    "Compactness",
    "Kernel_Length",
    "Kernel_Width",
    "Asymmetry",
    "Kernel_Groove_Length",
    "Class"
]


data.fillna(data.mean(numeric_only=True), inplace=True)


print("\nDuplicate Rows Before Removal:")
print(data.duplicated().sum())


X = data.drop("Class", axis=1)
y = data["Class"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


model = MLPClassifier(
    hidden_layer_sizes=(10, 10),
    max_iter=1000,
    random_state=42
)

model.fit(X_train, y_train)


y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)


data.hist(figsize=(10, 8))
plt.suptitle("Feature Distribution – Seeds Dataset")
plt.show()


cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()


def predict_seed():
    try:
        values = [
            float(area.get()),
            float(perimeter.get()),
            float(compactness.get()),
            float(kernel_length.get()),
            float(kernel_width.get()),
            float(asymmetry.get()),
            float(groove.get())
        ]

        values = scaler.transform([values])
        prediction = model.predict(values)[0]

        seed_map = {1: "Kama", 2: "Rosa", 3: "Canadian"}

        messagebox.showinfo(
            "Prediction Result",
            f"Predicted Seed Type: {seed_map[prediction]}"
        )

    except:
        messagebox.showerror("Error", "Enter valid numeric values only")



root = tk.Tk()
root.title("Seeds Dataset Prediction System")
root.geometry("520x620")
root.configure(bg="#f0f0f0")

tk.Label(root, text="Seeds Dataset Prediction",
         font=("Arial", 18, "bold"), bg="#f0f0f0").pack(pady=10)

labels = [
    "Area", "Perimeter", "Compactness",
    "Kernel Length", "Kernel Width",
    "Asymmetry Coefficient", "Kernel Groove Length"
]

entries = []

for label in labels:
    tk.Label(root, text=label, bg="#f0f0f0").pack()
    entry = tk.Entry(root)
    entry.pack(pady=3)
    entries.append(entry)

area, perimeter, compactness, kernel_length, kernel_width, asymmetry, groove = entries

tk.Button(root, text="Predict", command=predict_seed,
          bg="green", fg="white", width=20).pack(pady=15)

# Footer
tk.Label(
    root,
    text="Project Name: Seeds Dataset\nSubmitted By: Minahil Umer & Ayesha Khan",
    font=("Arial", 10),
    bg="#f0f0f0"
).pack(side="bottom", pady=10)

root.mainloop()


