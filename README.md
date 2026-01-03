📌 c3_wifi_knn.py — Wifi Localization (Classification)

Bu dosya, Wifi Localization veri seti kullanılarak
k-Nearest Neighbors (kNN) algoritması ile gerçekleştirilen
bir sınıflandırma çalışmasını içermektedir.

🔹 Veri Seti

Veri seti .mat formatındadır ve aşağıdaki bileşenlerden oluşmaktadır:

feat → Giriş özellikleri (2000 örnek × 7 özellik)

lbl → Sınıf etiketleri (4 farklı sınıf)

Sınıf etiketleri, model uyumluluğu için tek boyutlu hale getirilmiştir.

🔹 Uygulanan Adımlar

Model eğitimi ve değerlendirme sürecinde aşağıdaki işlemler gerçekleştirilmiştir:

Veri seti Python ortamına aktarılmıştır

Sınıf dağılımı analiz edilmiş ve bar grafiği ile görselleştirilmiştir

Model değerlendirmesi için 3-fold cross validation uygulanmıştır

Her fold için kNN sınıflandırıcı eğitilmiş ve test edilmiştir

Performans ölçümü için Accuracy (ACC) ve F-Score metrikleri hesaplanmıştır

Son fold üzerinden Confusion Matrix oluşturularak görselleştirilmiştir

🔹 Elde Edilen Sonuçlar

3-fold cross validation sonucunda elde edilen ortalama performans değerleri:

Accuracy: %98.25

F-Score: %98.25

Bu sonuçlar, kNN algoritmasının Wifi Localization veri seti üzerinde
oldukça yüksek ve kararlı bir sınıflandırma başarısı sağladığını
göstermektedir.

📌 r1_algerian_knn.py — Algerian Forest Fires (Regression)

Bu dosya, Algerian Forest Fires veri seti üzerinde
kNN regresyon algoritması kullanılarak gerçekleştirilen
bir regresyon çalışmasını içermektedir.

🔹 Veri Seti

Veri seti .mat formatındadır ve aşağıdaki bileşenlerden oluşmaktadır:

feat → Giriş özellikleri (243 örnek × 9 özellik)

lbl → Hedef değişken (sayısal çıktı)

Hedef değişken, model uyumluluğu için tek boyutlu vektöre dönüştürülmüştür.

🔹 Uygulanan Adımlar

Model eğitimi ve değerlendirme sürecinde aşağıdaki işlemler uygulanmıştır:

Veri seti Python ortamına aktarılmıştır

3-fold cross validation yöntemi kullanılmıştır

Her fold için kNN regresyon modeli eğitilmiş ve test edilmiştir

Performans değerlendirmesi için MAE ve SMAPE metrikleri hesaplanmıştır

Model davranışını görselleştirmek amacıyla x = y grafiği çizilmiştir

🔹 Elde Edilen Sonuçlar

3-fold cross validation sonucunda elde edilen ortalama performans değerleri:

MAE: 1.67

SMAPE: %32.4

Bu sonuçlar, modelin genel eğilimi başarılı şekilde yakalayabildiğini,
ancak veri setinin doğası gereği bazı örneklerde tahmin hatalarının
oluştuğunu göstermektedir.

