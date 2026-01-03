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

<img width="545" height="117" alt="Ekran görüntüsü 2026-01-03 151415" src="https://github.com/user-attachments/assets/42109f2b-4eea-488d-89e7-3bccadfcb8aa" />

<img width="795" height="681" alt="Ekran görüntüsü 2026-01-03 140810" src="https://github.com/user-attachments/assets/e363a133-351a-4326-8bdb-1631367476f7" />

<img width="797" height="682" alt="Ekran görüntüsü 2026-01-03 140824" src="https://github.com/user-attachments/assets/52dd46ff-cd1a-42ce-b42a-e5c20ac2596d" />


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

<img width="442" height="94" alt="Ekran görüntüsü 2026-01-03 151430" src="https://github.com/user-attachments/assets/025cd8d0-73bc-4455-b48e-3a4e03fe17b8" />

<img width="803" height="679" alt="Ekran görüntüsü 2026-01-03 141609" src="https://github.com/user-attachments/assets/166b235e-15a1-4118-9935-bc82bb6226b6" />


Bu sonuçlar, modelin genel eğilimi başarılı şekilde yakalayabildiğini,
ancak veri setinin doğası gereği bazı örneklerde tahmin hatalarının
oluştuğunu göstermektedir.

