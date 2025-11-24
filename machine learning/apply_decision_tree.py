# apply_decision_tree.py
import pandas as pd
import time
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, log_loss, confusion_matrix, classification_report


# -----------------------------
# 1) Carregar dataset
# -----------------------------

df = pd.read_excel("datasets/dataset_consolidado_final.xlsx")

# -----------------------------
# 2) Separar X e y + codificar alvo
# -----------------------------
X = df.drop(columns=["resultado"])
y = df["resultado"].astype(str)  # garantir string antes de codificar

le = LabelEncoder()
y_enc = le.fit_transform(y)  # classes numericas: 0,1,2

# -----------------------------
# 3) Dividir treino/teste (preservando ordem temporal)
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.30, shuffle=False
)

# -----------------------------
# 4) GridSearchCV para Decision Tree (CART - Gini)
# -----------------------------
dt = DecisionTreeClassifier(criterion="gini", random_state=42)

param_grid = {
    "max_depth": [5, 10, 15, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 5],
    "ccp_alpha": [0.0, 0.0001, 0.001]  # poda mínima (pre-pruning)
}

grid = GridSearchCV(
    estimator=dt,
    param_grid=param_grid,
    scoring="accuracy",
    cv=5,
    n_jobs=-1,
    verbose=2
)

start = time.time()
grid.fit(X_train, y_train)
end = time.time()

print("\n==============================================")
print(" MELHORES HIPERPARÂMETROS ")
print("==============================================")
print(grid.best_params_)
print(f"Tempo total da busca: {end - start:.2f} segundos\n")

# -----------------------------
# 5) Treinar modelo final com melhores parâmetros
# -----------------------------
best_dt = grid.best_estimator_
best_dt.fit(X_train, y_train)

# -----------------------------
# 6) Avaliação no conjunto de teste
# -----------------------------
y_pred = best_dt.predict(X_test)

y_proba = best_dt.predict_proba(X_test)

logloss_val = log_loss(y_test, y_proba)
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0)

print("==============================================")
print(" RESULTADOS DA ÁRVORE DE DECISÃO (TESTE)")
print("==============================================")
print(f"Acurácia:      {acc:.4f}")
print(f"Precisão:      {prec:.4f}")
print(f"Recall:        {rec:.4f}")
print(f"F1-Score:      {f1:.4f}")
print(f"LogLoss:       {logloss_val:.4f}")
print("\nMatriz de Confusão:")
print(cm)
print("\nClassification Report:")
print(report)
print("==============================================\n")

# -----------------------------
# 7) Importância das features
# -----------------------------
feat_importances = pd.DataFrame({
    "feature": X.columns,
    "importance": best_dt.feature_importances_
}).sort_values("importance", ascending=False)

print("Top features por importância:")
print(feat_importances.head(20).to_string(index=False))

# Opcional: salvar modelo e importâncias
# from joblib import dump
# dump(best_dt, "best_decision_tree.joblib")
# feat_importances.to_csv("decision_tree_feature_importances.csv", index=False)
