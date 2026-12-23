##########Question 4
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
# 1. Load dataset
data = load_breast_cancer()
X = data.data
y = data.target
# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# 3. Apply Standard Scaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# 4. Create classification models
models = {
    'KNN': KNeighborsClassifier(n_neighbors=7),
    'SVM': SVC(),
    'Random Forest': RandomForestClassifier(
        n_estimators=100, random_state=42
    )
}
results = []
# 5. Train and evaluate models
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-score': f1
    })
    print("\nModel:", name)
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    # 6. Display confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=data.target_names
    )
    disp.plot(cmap='Blues')
    plt.title(name + " Confusion Matrix")
    plt.show()
# 7. Compare models
results_df = pd.DataFrame(results)
print("\nModels Comparison:")
print(results_df.round(4).to_string(index=False))
# Find the best model based on F1-score
best_model = results_df.loc[
    results_df['F1-score'].idxmax()
]
print("\nBest Model:", best_model['Model'])
print("Best F1-score:", round(best_model['F1-score'], 4))

#1. Why do we use Feature Scaling?

#Feature scaling is important because numerical features may have different ranges.
# It helps algorithms like KNN and SVM work better by making features have a similar scale.

#2. Why do we use Confusion Matrix?

#Confusion Matrix is used to show the correct and incorrect predictions for each class.
# It helps us understand the performance of the classification model.

#3. Why do we use F1-score?

#F1-score combines Precision and Recall into one value.
# It helps compare models and find a good balance between both metrics.

#4. Conclusion
# SVM is the best model because it achieved the highest F1-score (0.9861)
# and the highest accuracy (0.9825). It misclassified only 2 of 114 test samples.
# KNN ranked second (F1-score = 0.9796, 3 errors). It had the highest recall (1.0),
# but lower precision (0.9600) than SVM.
# Random Forest had the lowest performance (F1-score = 0.9655, 5 errors).