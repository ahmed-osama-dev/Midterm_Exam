####Question 3
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
# 1. Load Iris dataset
data = load_iris()
X = data.data
y = data.target
# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# 3. Create Random Forest model
model = RandomForestClassifier(random_state=42)
# 4. Define parameters
param_grid = {
    'n_estimators': [50, 100, 150],
    'max_depth': [2, 3, 5, None],
    'min_samples_split': [2, 4, 6]
}
# 5. Apply GridSearchCV with 5-fold cross-validation
grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=5,
    scoring='accuracy'
)
grid_search.fit(X_train, y_train)
# 6. Display best parameters
print("Best Parameters:")
print(grid_search.best_params_)
print("\nBest Cross Validation Score:")
print(grid_search.best_score_)
# 7. Evaluate final model
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("\nTest Accuracy:", round(accuracy, 4))
print("\nClassification Report:")
print(classification_report(
    y_test, y_pred, target_names=data.target_names
))
#1. What is GridSearchCV?

#GridSearchCV is a technique used to find the best hyperparameters for a machine learning model. 
#It tests different parameter combinations and selects the best one based on the evaluation score.

#2. What is 5-Fold Cross-Validation?
#5-Fold Cross-Validation divides the training data into five parts. 
#The model is trained five times, using four parts for training and one part for validation each time.
 #This helps evaluate the model more reliably.

#3. Difference between Cross-Validation and Train-Test Split
#Train-Test Split | Cross-Validation
#Divides data into training and testing sets. | Divides training data into 5 folds.
#Evaluates the model once. | Evaluates the model five times.
#Simple and fast. | More reliable for model selection.
#Used for final evaluation. | Used for tuning and validation.

#4. Conclusion
# GridSearchCV helps find the best Random Forest parameters by testing different combinations.
# The best parameters were max_depth=3, min_samples_split=2 and n_estimators=50.
# The model achieved 95.83% cross-validation accuracy and 96.67% test accuracy
# (29 of 30 samples were classified correctly). The close results suggest that
# the model generalizes well to unseen data.
 