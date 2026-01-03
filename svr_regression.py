import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error

def smape(y_true, y_pred, eps=1e-8):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred) + eps)
    return 100.0 * np.mean(2.0 * np.abs(y_pred - y_true) / denom)

def svr_regression(X_train, X_test, y_train, y_test):
    
    # Ölçeklendirme 
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)

    # Modeli yapılandırma ve eğitme
    svr_model = SVR(kernel='rbf', C=10.0, epsilon=0.1, gamma='scale')
    svr_model.fit(X_train_scaled, y_train)

    # Tahmin
    y_pred = svr_model.predict(X_test_scaled)

    # Başarı metrikleri hesaplama
    mae = mean_absolute_error(y_test, y_pred)
    svr_smape = smape(y_test, y_pred)

    print("\n--- Model Sonuçları ---")
    print(f"\nMean Absolute Error (MAE): {mae: .4f}")
    print(f"SMAPE: {svr_smape: .4f}")

    # Başarı metriklerini bir araya toplama
    metrics = {
        'mae': mae,
        'smape': svr_smape
    }

    return svr_model, scaler_X, metrics