import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import graphviz
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_graphviz
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier

# ---------------------------------
#Load the dataset
df = pd.read_csv('heart_disease.csv')  
#View first few rows
print(df.head())

#---------------------------------
#Split the dataset
#Features and labels
X = df.drop('target', axis=1)
y = df['target']
#Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

#---------------------------------
#Train Decision Tree
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

#Predict and check accuracy
y_pred = dt.predict(X_test)
dt_accuracy = accuracy_score(y_test, y_pred)
print(f"Decision Tree Accuracy (default): {dt_accuracy:.4f}")

#---------------------------------
#Limit depth to prevent overfitting
dt_limited = DecisionTreeClassifier(max_depth=3, random_state=42)
dt_limited.fit(X_train, y_train)

y_pred_limited = dt_limited.predict(X_test)
dt_limited_accuracy = accuracy_score(y_test, y_pred_limited)
print(f"Decision Tree Accuracy (max_depth=3): {dt_limited_accuracy:.4f}")

#---------------------------------
#Visualize the decision tree
#Export as DOT file 
dot_data = export_graphviz(dt, out_file=None, 
                           feature_names=X.columns,
                           class_names=['No Disease', 'Disease'],
                           filled=True, rounded=True, special_characters=True)

graph = graphviz.Source(dot_data)
graph.render("decision_tree")  #save as PDF
print("Decision Tree saved as decision_tree.pdf")

#---------------------------------
#Train Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)
rf_accuracy = accuracy_score(y_test, y_pred_rf)
print(f"Random Forest Accuracy: {rf_accuracy:.4f}")

#---------------------------------
#Feature importance visualization
importances = rf.feature_importances_
feat_imp = pd.DataFrame({
    'Feature': X.columns,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

#Plot
plt.figure(figsize=(10,6))
sns.barplot(data=feat_imp, x='Importance', y='Feature')
plt.title("Feature Importances (Random Forest)")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()
print("Feature importance plot saved as feature_importance.png")

#---------------------------------
#5-fold cross-validation
dt_scores = cross_val_score(dt, X, y, cv=5)
rf_scores = cross_val_score(rf, X, y, cv=5)

print(f"Decision Tree CV Accuracy: {dt_scores.mean():.4f}")
print(f"Random Forest CV Accuracy: {rf_scores.mean():.4f}")