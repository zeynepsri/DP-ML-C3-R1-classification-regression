from scipy.io import loadmat
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error

data = loadmat("Algerian_forest_fires.mat")

X = data["feat"]
y = data["lbl"]

print("X şekli:", X.shape)
print("y şekli:", y.shape)

y_flat = y.flatten()
knn = KNeighborsRegressor(n_neighbors=5)
kf = KFold(n_splits=3, shuffle=True, random_state=42)

def smape(y_true, y_pred):
    denominator = np.abs(y_true) + np.abs(y_pred)
    non_zero_idx = denominator != 0

    return 100 * np.mean(
        2 * np.abs(y_pred[non_zero_idx] - y_true[non_zero_idx]) /
        denominator[non_zero_idx]
    )


mae_list = []
smape_list = []

for train_idx, test_idx in kf.split(X):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y_flat[train_idx], y_flat[test_idx]

    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)

    mae_list.append(mean_absolute_error(y_test, y_pred))
    smape_list.append(smape(y_test, y_pred))

print("Ortalama MAE:", np.mean(mae_list))
print("Ortalama SMAPE:", np.mean(smape_list))

plt.scatter(y_test, y_pred)
plt.plot(y_test, y_test)
plt.xlabel("Gerçek Değer")
plt.ylabel("Tahmin")
plt.title("x = y Grafiği - kNN (R1)")
plt.show()