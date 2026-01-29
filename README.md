# 🧠 Mental Sağlık Riski Tahminleme Projesi

Bu proje, bireylerin demografik özellikleri ve yaşam alışkanlıkları üzerinden mental sağlık risklerini tahmin etmek amacıyla geliştirilmiş uçtan uca (end-to-end) bir makine öğrenmesi çalışmasıdır.

## 📊 Veri Seti Özellikleri
* **Satır Sayısı:** 292,365
* **Öznitelik Sayısı:** 17 Sütun
* **Temel Değişkenler:** Cinsiyet, Meslek, Aile Öyküsü, Sosyal Zayıflık Hissi, Başa Çıkma Zorluğu vb.

## 🛠️ Uygulanan Teknik Süreçler
Proje, verinin ham halinden model aşamasına kadar 8 temel adımdan oluşan bir iş akışını (workflow) takip eder:

1. **Veri Temizliği:** Gürültülü verilerin azaltılması ve tutarsızlıkların giderilmesi.
2. **Standardizasyon:** `NaN` değerlerin ve metin tabanlı (string) ifadelerin (`strip()`) standardize edilmesi.
3. **Eksik Veri Yönetimi:** Sayısal ve kategorik eksik verilerin uygun yöntemlerle doldurulması.
4. **Öznitelik Mühendisliği:** Model için anlamlı olmayan `Timestamp` gibi alanların elenmesi.
5. **Feature Selection (Hibrit Yaklaşım):** - İstatistiksel Seçim
   - Model Tabanlı Seçim
   - Hibrit Seçim stratejileri uygulanmıştır.
6. **Pipeline Mimarisi:** Veri dönüştürme ve modelleme süreçlerinin `Pipeline` yapısı ile otomatize edilmesi.
7. **Encoding:** Kategorik veriler için `One-Hot Encoding` uygulaması.
8. **Validasyon:** Modelin doğrulanması ve sınıf dengesinin (Balance Check) kontrol edilmesi.

## 🚀 Kullanılan Teknolojiler
* **Python** (Pandas, NumPy, Scikit-learn)
* **Görselleştirme:** Matplotlib, Seaborn
* **Modelleme:** ML Sınıflandırma Algoritmaları

## 🎓 Akademik Çıkarım
Bu çalışma, büyük ölçekli veri setlerinde veri ön işlemenin ve doğru özellik seçimi (feature selection) yöntemlerinin model performansı üzerindeki kritik etkisini kanıtlamaktadır.
