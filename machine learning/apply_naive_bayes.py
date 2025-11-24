import pandas as pd
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, log_loss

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
# 2. Divisão treino/teste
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
# 4. Treinar Gaussian Naive Bayes
# =====================================================

nb = GaussianNB(var_smoothing=1e-9)

inicio = time.time()
nb.fit(X_train, y_train)
fim = time.time()

treino_tempo = fim - inicio

# =====================================================
# 5. Avaliação
# =====================================================

y_pred = nb.predict(X_test)
y_prob = nb.predict_proba(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
logloss_val = log_loss(y_test, y_prob)

# =====================================================
# 6. Imprimir resultados
# =====================================================

print("==============================================")
print(" RESULTADOS DO NAIVE BAYES ")
print("==============================================")
print(f"Acurácia:      {acc:.4f}")
print(f"Precisão:      {prec:.4f}")
print(f"Recall:        {rec:.4f}")
print(f"F1-Score:      {f1:.4f}")
print(f"LogLoss:       {logloss_val:.4f}")
print(f"Tempo:         {treino_tempo:.4f} s")
print("==============================================")
