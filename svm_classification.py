import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def svm_classification(X_train, X_test, y_train, y_test):

    # Ölçeklendirme
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)

    # Model eğitimi
    svm_model = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
    svm_model.fit(X_train_scaled, y_train)

    # Tahmin
    y_pred = svm_model.predict(X_test_scaled)

    # Başarı metrikleri hesaplama
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    # Raporlama
    print("\n--- Model Sonuçları ---")
    print(f"\nBaşarı Oranı (ACC): %{acc*100:.2f}")
    print("\nSınıflandırma Raporu:", report)

    # Görselleştirme
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('\nSVM Sonuçları\n')
    plt.show()

    # Başarı metriklerini bir araya toplama
    metrics = {
        'acc': acc,
        'cm': cm,
        'report': report
    }

    return svm_model, scaler_X, metrics