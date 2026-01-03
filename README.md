c3_wifi_knn.py — Wifi Localization (Classification)

Bu dosya, Wifi Localization veri seti üzerinde kNN sınıflandırma
algoritması kullanılarak gerçekleştirilen sınıflandırma çalışmasını
içermektedir.

Veri seti .mat formatındadır ve aşağıdaki bileşenlerden oluşmaktadır:

feat: Giriş özellikleri (2000 örnek, 7 özellik)

lbl: Sınıf etiketleri (4 farklı sınıf)

Model eğitimi ve değerlendirme sürecinde aşağıdaki adımlar izlenmiştir:

Veri seti Python ortamına aktarılmıştır

Sınıf etiketleri düzleştirilerek (flatten) sklearn uyumlu hale getirilmiştir

Sınıf dağılımı analiz edilerek bar grafiği ile görselleştirilmiştir

3-fold cross validation yöntemi uygulanmıştır

Her fold için kNN sınıflandırıcı eğitilmiş ve test edilmiştir

Performans ölçümü için Accuracy (ACC) ve F-Score metrikleri hesaplanmıştır

Son fold üzerinden Confusion Matrix oluşturularak görselleştirilmiştir

3-fold cross validation sonucunda elde edilen ortalama performans değerleri:

Accuracy: %98.25

F-Score: %98.25

Elde edilen sonuçlar, kNN algoritmasının Wifi Localization veri seti
üzerinde oldukça yüksek bir sınıflandırma başarısı sağladığını
göstermektedir.

r1_algerian_knn.py — Algerian Forest Fires (Regression)

Bu dosya, Algerian Forest Fires veri seti üzerinde kNN regresyon
algoritması kullanılarak gerçekleştirilen regresyon çalışmasını
içermektedir.

Veri seti .mat formatındadır ve aşağıdaki bileşenlerden oluşmaktadır:

feat: Giriş özellikleri (243 örnek, 9 özellik)

lbl: Hedef değişken (sayısal çıktı)

Model eğitimi ve değerlendirme sürecinde aşağıdaki adımlar izlenmiştir:

Veri seti Python ortamına aktarılmıştır

Hedef değişken vektörü düzleştirilmiştir (flatten)

3-fold cross validation yöntemi uygulanmıştır

Her fold için kNN regresyon modeli eğitilmiş ve test edilmiştir

Performans ölçümü için MAE ve SMAPE metrikleri hesaplanmıştır

Regresyon performansını görselleştirmek amacıyla x = y grafiği çizilmiştir

3-fold cross validation sonucunda elde edilen ortalama performans değerleri:

MAE: 1.67

SMAPE: %32.4

Bu sonuçlar, modelin genel eğilimi yakalayabildiğini ancak veri setinin
doğası gereği bazı örneklerde tahmin hatalarının bulunduğunu
göstermektedir.

