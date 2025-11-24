# apply_random_forest.py
import pandas as pd
import time
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, log_loss, confusion_matrix, classification_report
)

# -----------------------------------------
# 1) Carregar dataset
# -----------------------------------------
df = pd.read_excel("datasets/dataset_consolidado_final.xlsx")

# -----------------------------------------
# 2) Separar X e y + codificar a variável alvo
# -----------------------------------------
X = df.drop(columns=["resultado"])
y = df["resultado"].astype(str)

le = LabelEncoder()
y_enc = le.fit_transform(y)

# -----------------------------------------
# 3) Divisão treino/teste preservando sequência temporal
# -----------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.30, shuffle=False
)

# -----------------------------------------
# 4) Configuração do Random Forest + GridSearchCV
# -----------------------------------------
rf = RandomForestClassifier(random_state=42)

param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [10, 15, 20, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 5],
    "max_features": ["sqrt", "log2", None],
}

grid = GridSearchCV(
    estimator=rf,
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
print(" MELHORES HIPERPARÂMETROS (Random Forest) ")
print("==============================================")
print(grid.best_params_)
print(f"Tempo total da busca: {end - start:.2f} segundos\n")

# -----------------------------------------
# 5) Treinar o modelo final com os melhores parâmetros
# -----------------------------------------
best_rf = grid.best_estimator_
best_rf.fit(X_train, y_train)

# -----------------------------------------
# 6) Avaliação
# -----------------------------------------
y_pred = best_rf.predict(X_test)

# LogLoss
y_proba = best_rf.predict_proba(X_test)
logloss_val = log_loss(y_test, y_proba)


acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0)

print("==============================================")
print(" RESULTADOS DO RANDOM FOREST (TESTE)")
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

# -----------------------------------------
# 7) Importância das Variáveis
# -----------------------------------------
feat_importances = pd.DataFrame({
    "feature": X.columns,
    "importance": best_rf.feature_importances_
}).sort_values("importance", ascending=False)

print("Top features por importância:")
print(feat_importances.head(20).to_string(index=False))
