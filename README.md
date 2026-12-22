# King County Ev Fiyatı Tahmini
## Problem: evin özelliklerinden satış fiyatını tahmin etmek, regresyon
## Veri Seti
Kaggle: https://www.kaggle.com/datasets/harlfoxem/housesalesprediction
(21.613 satır, 21 sütun, 2014–2015 satışları)
## Amaç:
## Kurulum
```
git clone https://github.com/Esmaa22/king-county-house-price.git
cd king-county-house-price
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Uygulamayı çalıştırma
```
streamlit run app/app.py
```

## Notebook'ları çalıştırma
Kaggle'dan `kc_house_data.csv` dosyasını indirip `data/` klasörüne koyun.

## Sonuçlar (test verisi)
| Model | MAE | R² |
|---|---|---|
| Linear Regression | 109.026 $ | 0,761 |
| Random Forest | 68.569 $ | 0,868 |
| XGBoost | 66.555 $ | 0,869 |
| **XGBoost (optimize)** | **63.184 $** | **0,884** |