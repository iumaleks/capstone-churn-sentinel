import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

# 1. Load Data (데이터 로드)
# Убедись, что файл .csv лежит в той же папке
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

# 2. Preprocessing (데이터 전처리)
# Выбираем ключевые признаки для нашего MVP
features = ['gender', 'SeniorCitizen', 'tenure', 'Contract', 'MonthlyCharges']
X = df[features].copy()
y = df['Churn'].map({'Yes': 1, 'No': 0})

# Превращаем текст в цифры
X['gender'] = X['gender'].map({'Male': 1, 'Female': 0})
X['Contract'] = X['Contract'].map({'Month-to-month': 0, 'One year': 1, 'Two year': 2})
X = X.fillna(0)

# Разделяем на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("🚀 Starting training...")

# --- Model 1: Logistic Regression ---
lr = LogisticRegression()
lr.fit(X_train, y_train)
joblib.dump(lr, 'lr_model.pkl')
print(f"✅ Logistic Regression Score: {accuracy_score(y_test, lr.predict(X_test)):.4f}")

# --- Model 2: Random Forest ---
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
joblib.dump(rf, 'rf_model.pkl')
print(f"✅ Random Forest Score: {accuracy_score(y_test, rf.predict(X_test)):.4f}")

# --- Model 3: XGBoost ---
# Здесь нам и пригодился libomp
xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb.fit(X_train, y_train)
joblib.dump(xgb, 'xgb_model.pkl')
print(f"✅ XGBoost Score: {accuracy_score(y_test, xgb.predict(X_test)):.4f}")

# --- Model 4: Deep Learning (ANN) ---
ann = tf.keras.models.Sequential([
    tf.keras.layers.Dense(16, activation='relu', input_shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(8, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])
ann.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
ann.fit(X_train, y_train, epochs=15, batch_size=32, verbose=0)
ann.save('ann_model.h5')
ann_acc = ann.evaluate(X_test, y_test, verbose=0)[1]
print(f"✅ Neural Network (ANN) Score: {ann_acc:.4f}")

print("\n🎉 All models trained and saved successfully!")