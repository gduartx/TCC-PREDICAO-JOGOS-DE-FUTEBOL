import pandas as pd
import time
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, log_loss
)

# =====================================================
# 1. Carregar dataset
# =====================================================

df = pd.read_excel("datasets/dataset_consolidado_final.xlsx")

# Separar X e y
X = df.drop(columns=["resultado"])
y = df["resultado"]

# Codificar o alvo
le = LabelEncoder()
y = le.fit_transform(y)

# =====================================================
# 2. Divisão treino/teste preservando ordem temporal
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, shuffle=False
)

# =====================================================
# 3. Padronização
# =====================================================

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =====================================================
# 4. GridSearchCV — arquitetura, alpha, learning_rate
# =====================================================

param_grid = {
    "hidden_layer_sizes": [
        (128, 64, 32),
        (128, 64),
        (64,),
        (256, 128, 64),
        (256, 128, 64, 32)
    ],
    "activation": ["relu"],
    "solver": ["adam"],
    "alpha": [0.0001, 0.001, 0.01],
    "learning_rate": ["constant", "adaptive"]
}

# Durante o GridSearch: early_stopping DESATIVADO (evita erros)
mlp_base = MLPClassifier(
    max_iter=500,
    early_stopping=False,
    random_state=42
)

grid = GridSearchCV(
    estimator=mlp_base,
    param_grid=param_grid,
    scoring="accuracy",
    cv=5,
    n_jobs=-1,
    verbose=2
)

# Executar a busca
inicio = time.time()
grid.fit(X_train, y_train)
fim = time.time()

print("\n==============================================")
print(" MELHORES HIPERPARÂMETROS ")
print("==============================================")
print(grid.best_params_)
print(f"\nTempo total da busca: {fim - inicio:.2f} segundos\n")

# =====================================================
# 5. Treinar o modelo FINAL com early_stopping ATIVADO
# =====================================================

best_params = grid.best_params_

best_mlp = MLPClassifier(
    **best_params,
    max_iter=500,
    early_stopping=True,
    validation_fraction=0.2,
    n_iter_no_change=25,
    random_state=42
)

best_mlp.fit(X_train, y_train)

# =====================================================
# 6. Avaliação do modelo
# =====================================================

y_pred = best_mlp.predict(X_test)
y_prob = best_mlp.predict_proba(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
logloss_val = log_loss(y_test, y_prob)

print("==============================================")
print(" RESULTADOS DA REDE NEURAL ")
print("==============================================")
print(f"Acurácia:      {acc:.4f}")
print(f"Precisão:      {prec:.4f}")
print(f"Recall:        {rec:.4f}")
print(f"F1-Score:      {f1:.4f}")
print(f"LogLoss:       {logloss_val:.4f}")
print("==============================================")
