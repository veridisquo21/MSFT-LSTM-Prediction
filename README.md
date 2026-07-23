# 📈 MSFT Stock Price Prediction with Multivariate LSTM
Bu proje, Microsoft (MSFT) hisse senedi fiyatlarını tahmin etmek amacıyla PyTorch kullanılarak geliştirilmiş çok değişkenli (multivariate) bir Derin Öğrenme (Deep Learning) modelidir. 

Finansal zaman serileri, doğası gereği yüksek gürültü (noise) içeren ve tek boyutlu analizlerle tahmin edilmesi zor olan veri yapılarıdır. Bu çalışmada, bir sinyal işleme (signal processing) vizyonuyla hareket edilerek, tek bir veri noktasına odaklanmak yerine **Açılış, En Düşük, En Yüksek, Kapanış ve Hacim** verileri birleştirilmiş (Sensor Fusion) ve modelin anlık gürültülerden etkilenmeden ana trendi yakalaması hedeflenmiştir.

## 🚀 Projenin Gelişim Süreci ve İyileştirmeler

Bu proje doğrudan son haliyle yazılmamış, makine öğrenmesi prensiplerine uygun olarak adım adım (iteratif) geliştirilmiştir:

### Versiyon 1.0: Temel Model (Baseline)
* **Yapı:** Tek değişkenli (Sadece `Close` fiyatı), 30 günlük pencere boyutu (sliding window), 32 nöronlu 2 katmanlı LSTM, 100 Epoch.
* **Gözlem:** Model fiyatın genel yönünü kavradı ancak yüksek tepe ve derin dip noktalarında "ortalamaya çekilme" (regression to the mean) eğilimi göstererek muhafazakar tahminler üretti.

### Versiyon 2.0: Hiperparametre Optimizasyonu
* **Yapı:** Pencere boyutu 60 güne, nöron sayısı 64'e, eğitim döngüsü 200 epoch'a çıkarıldı.
* **Gözlem:** Modelin hafıza kapasitesi ve işlem gücü arttığı için borsa dalgalanmalarındaki "amplitüd" (genlik) daha isabetli yakalandı. Ancak modelin karmaşıklığının artması, eğitim verisini ezberleme (overfitting) riskini doğurdu.

### Versiyon 3.0: Profesyonel Çok Değişkenli Model (Final)
* **Çoklu Sinyal Entegrasyonu:** Modele `Open, High, Low, Volume, Close` verilerinin tamamı (5 boyutlu girdi) beslendi. 
* **Dropout Filtresi:** LSTM ağına `%20 Dropout` eklendi. Bu sayede modelin anlık gürültüleri ezberlemesi engellenerek asıl matematiği genelleştirmesi sağlandı.
* **Dinamik Öğrenme Hızı (StepLR):** Optimizasyon sürecinin sonlarına doğru daha hassas yakınsama (convergence) elde etmek için öğrenme oranı her 50 epoch'ta bir yarıya düşürülecek şekilde ayarlandı.

## 🛠️ Kullanılan Teknolojiler
* **Dil:** Python
* **Derin Öğrenme Framework'ü:** PyTorch
* **Veri İşleme:** Pandas, NumPy, Scikit-Learn
* **Veri Kaynağı:** Yahoo Finance (`yfinance`)
* **Görselleştirme:** Matplotlib

## ⚙️ Kurulum ve Kullanım

Projeyi kendi bilgisayarınızda çalıştırmak için aşağıdaki adımları izleyebilirsiniz:

1. Depoyu klonlayın:
   ```bash
   git clone [https://github.com/KULLANICI_ADIN/MSFT-LSTM-Prediction.git](https://github.com/veridisquo21/MSFT-LSTM-Prediction.git)