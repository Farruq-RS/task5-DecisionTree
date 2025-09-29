# Decision Trees and Random Forests

## Objective

Learn how to use tree-based machine learning models for classification using the Heart Disease dataset. The goal is to compare Decision Trees and Random Forests, visualize the models, and evaluate their performance.

---

## Dataset

- **Name:** Heart Disease Dataset  
- **Source:** (https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)  
- **Filename:** `heart_disease.csv`

---

## Tools Used

- Python
- Pandas
- Scikit-learn
- Graphviz
- Matplotlib
- Seaborn

---

## Steps Performed

- Loaded and explored the Heart Disease dataset.
- Trained a **Decision Tree Classifier** and visualized it using Graphviz.
- Controlled the tree depth to reduce **overfitting**.
- Trained a **Random Forest Classifier**.
- Compared accuracy scores between:
  - Decision Tree (default)
  - Decision Tree (max_depth=3)
  - Random Forest
- Interpreted **feature importances** using a bar plot.
- Evaluated all models using **5-fold cross-validation**.

---

##  Results

| Model                       | Accuracy |
|----------------------------|----------|
| Decision Tree (default)    | ~`0.9708` |
| Decision Tree (max_depth=3)| ~`0.8052` |
| Random Forest              | ~`0.9805` |
| Decision Tree CV Accuracy  | ~`1.0000` |
| Random Forest CV Accuracy  | ~`0.9971` |

---

## Output Files

- `decision_tree.pdf` – Visualization of the decision tree
- `feature_importance.png` – Bar chart showing top features
- `heart.py` – Python source code
- `heart_disease.csv` – Dataset 
  
---

## How to Run

1. Install dependencies:
   pip install pandas scikit-learn matplotlib seaborn graphviz
2. Install Graphviz system software and add it to your system PATH.
3. Place heart_disease.csv in the project directory.
4. Run the Python script:
   python heart.py