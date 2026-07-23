# Gerekli kütüphaneleri projeme dahil ediyorum.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import root_mean_squared_error

# CUDA destekli bir ortam varsa hesaplamaları GPU'da, yoksa CPU'da yapacağım.
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Kullanılan cihaz:", device)
ticker = 'MSFT'
# Yahoo Finance üzerinden Microsoft'un hisse verilerini indiriyorum.
df = yf.download(ticker, '2020-01-01')

# yfinance'ten gelen DataFrame'in sütunlarında oluşan MultiIndex yapısını (ikili başlık) temizliyorum.
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.droplevel(1)

# GÜNCELLEME: Modelime artık 5 farklı sinyal (özellik) besleyeceğim.
features = ['Open', 'High', 'Low', 'Volume', 'Close']

# Girdileri (X) ve Çıktıyı (Y) ayrı ayrı ölçeklendirmek için iki farklı scaler kullanıyorum.
# Çünkü tahminin sonunda grafiği çizerken sadece 'Close' değerini Dolar'a ($) geri çevireceğim.
scaler_X = StandardScaler()
scaler_Y = StandardScaler()

# Tüm 5 özelliği giriş için standartlaştırıyorum.
df_scaled = scaler_X.fit_transform(df[features])
# Sadece 'Close' fiyatını çıkış için standartlaştırıp hafızaya alıyorum.
scaler_Y.fit(df[['Close']])

print("Çok değişkenli veriler çekildi ve normalize edildi!")
df
df.Close.plot(figsize=(12, 8))
scaler = StandardScaler()

# Tek köşeli parantezi çift köşeli parantez [['Close']] ile değiştirdik
df['Close'] = scaler.fit_transform(df[['Close']])

# Biz bu kodla tüm fiyatları -3 ile +3 arasında (veya 0 ile 1 arasında) küçük sayılara dönüştürüyoruz. Buna Normalizasyon denir.
df.Close
seq_length = 60
data = []

# Veriyi 60 günlük matrisler halinde dilimliyorum.
for i in range(len(df_scaled) - seq_length):
    data.append(df_scaled[i:i+seq_length])

data = np.array(data)
train_size = int(0.8 * len(data))

# X: İlk 59 günün TÜM 5 verisi (Open, High, Low, Volume, Close)
# Y: 60. günün SADECE 'Close' verisi (features listesinde Close en sonda, yani index -1'de)
X_train = torch.from_numpy(data[:train_size, :-1, :]).float()
Y_train = torch.from_numpy(data[:train_size, -1, -1]).float().unsqueeze(1) # [batch, 1] boyutuna getiriyorum.

X_test = torch.from_numpy(data[train_size:, :-1, :]).float()
Y_test = torch.from_numpy(data[train_size:, -1, -1]).float().unsqueeze(1)

print("Eğitim ve Test tensörleri çok değişkenli (5 boyutlu) formata uyarlandı!")
class PredictionModel(nn.Module):
    # GÜNCELLEME: Dropout ekleyerek modelin eğitim verisini ezberlemesini (overfitting) engelliyorum.
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, dropout_rate=0.2):
        super(PredictionModel, self).__init__()
        
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        
        # dropout_rate=0.2 ile eğitim sırasında nöronların %20'si rastgele uyutulacak ve model genellemeyi öğrenecek.
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout_rate)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim, device=device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim, device=device)
        
        out, (hn, cn) = self.lstm(x, (h0.detach(), c0.detach()))
        out = self.fc(out[:, -1, :])
        return out

# DİKKAT: input_dim=5 oldu çünkü artık modele 5 farklı sütun besliyoruz.
model = PredictionModel(input_dim=5, hidden_dim=64, num_layers=2, output_dim=1, dropout_rate=0.2).to(device)
print("Çok değişkenli ve Dropout destekli sağlam LSTM Modeli oluşturuldu!")
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# GÜNCELLEME: Dinamik Öğrenme Hızı (Learning Rate Scheduler).
# Eğitim sırasında her 50 epoch'ta bir öğrenme hızını yarıya (gamma=0.5) düşürecek.
# Bu sayede model hedefe yaklaştıkça daha hassas ince ayarlar yapabilecek.
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

num_epochs = 200 

for epoch in range(num_epochs):
    model.train() 
    
    y_train_pred = model(X_train.to(device))
    loss = criterion(y_train_pred, Y_train.to(device))
    
    optimizer.zero_grad() 
    loss.backward()       
    optimizer.step()
    
    # Her döngü sonunda scheduler'ı bir adım ilerletip öğrenme hızını kontrol ediyorum.
    scheduler.step()
    
    if epoch % 10 == 0:
        # Anlık öğrenme hızını (lr) da ekrana yazdırıyorum ki değişimi görebilelim.
        current_lr = scheduler.get_last_lr()[0]
        print(f'Epoch {epoch} - Hata: {loss.item():.4f} - Öğrenme Hızı: {current_lr:.5f}')
        
print("Profesyonel eğitim tamamlandı!")
# Modeli test moduna alıyorum (Bu işlem Dropout katmanını devre dışı bırakır, tüm nöronlar sınava girer).
model.eval() 

with torch.no_grad(): 
    y_test_pred = model(X_test.to(device))

# Sadece Çıktı (Y) için oluşturduğum scaler'ı kullanarak tahminleri gerçek dolara ($) dönüştürüyorum.
y_test_pred_actual = scaler_Y.inverse_transform(y_test_pred.cpu().numpy())
Y_test_actual = scaler_Y.inverse_transform(Y_test.numpy())

# Test seti sonuçlarının grafiğe aktarılması
plt.figure(figsize=(12, 6))
plt.plot(Y_test_actual, label='Gerçek Fiyat', color='blue')
plt.plot(y_test_pred_actual, label='LSTM Tahmini', color='red', linestyle='dashed')
plt.title('Microsoft (MSFT) Hisse Senedi Fiyat Tahmini (Çok Değişkenli Pro Model)')
plt.xlabel('Zaman (Gün)')
plt.ylabel('Fiyat ($)')
plt.legend()
plt.grid(True)
plt.show()