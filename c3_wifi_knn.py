from scipy.io import loadmat
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


data = loadmat("wifi_localization.mat")

X = data["feat"]
y = data["lbl"]

print("X şekli (örnek x özellik):", X.shape)
print("y şekli:", y.shape)

print("Sınıf etiketleri:", np.unique(y))

y_flat = y.flatten()
classes, counts = np.unique(y_flat, return_counts=True)

plt.bar(classes, counts)
plt.xlabel("Sınıf")
plt.ylabel("Örnek Sayısı")
plt.title("Sınıf Dağılımı - Wifi Localization")
plt.xticks(classes)
plt.show()

kf = KFold(n_splits=3, shuffle=True, random_state=42)
knn = KNeighborsClassifier(n_neighbors=5)

acc_list = []
f1_list = []

for train_idx, test_idx in kf.split(X):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y_flat[train_idx], y_flat[test_idx]

    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)

    acc_list.append(accuracy_score(y_test, y_pred))
    f1_list.append(f1_score(y_test, y_pred, average="weighted"))

print("Ortalama Accuracy:", np.mean(acc_list))
print("Ortalama F1-Score:", np.mean(f1_list))


cm = confusion_matrix(y_test, y_pred)

plt.imshow(cm)
plt.title("Confusion Matrix - kNN (C3)")
plt.xlabel("Tahmin")
plt.ylabel("Gerçek")
plt.colorbar()
plt.show()


