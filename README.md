# King County Ev Fiyatı Tahmini

Bu projede, ABD'nin Washington eyaletindeki King County bölgesinde (Seattle ve çevresi) satılan evlerin özelliklerinden satış fiyatını tahmin eden bir makine öğrenmesi modeli geliştirdim ve modeli bir web uygulamasına dönüştürdüm.

## Problem tanımı

- **Tema:** Gayrimenkul
- **Problem türü:** Regresyon (hedef değişken: `price`)
- **Amaç:** En az üç modeli karşılaştırıp en iyisini, kullanıcının ev fiyatı tahmini alabildiği bir web uygulamasında kullanmak.

## Veri seti

- **Kaynak:** [Kaggle: House Sales in King County, USA](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction)
- **Boyut:** 21.613 satır, 21 sütun
- **Dönem:** 2014–2015 satışları
- **İçerik:** Oda ve banyo sayısı, yaşam alanı, arsa, yapı kalitesi, manzara, yapım yılı, konum ve satış fiyatı

## Keşifsel veri analizi

- Veri setinde eksik değer yok.
- Fiyat dağılımı sağa çarpık. Logaritması alınınca normal dağılıma yaklaştığı için modeller `log1p(price)` ile eğitildi.
- Fiyatla en ilişkili üç değişken: `sqft_living` (0,70), `grade` (0,67) ve `sqft_above` (0,61).
- `bedrooms` sütununda 0 değerli 13 kayıt ve 33 değerli 1 kayıt bulundu. Bunlar veri hatası kabul edildi.

## Veri ön işleme

1. Yatak odası veya banyo sayısı 0 olan kayıtlar ile 33 odalı kayıt çıkarıldı. Geriye 21.596 satır kaldı.
2. Yeni özellikler türetildi: `house_age` (satış anındaki ev yaşı), `is_renovated` (yenilendi mi) ve `has_basement` (bodrum var mı).
3. `id`, `date`, `yr_renovated` ve `zipcode` sütunları çıkarıldı. Konum bilgisi `lat` ve `long` ile korundu.
4. Veri %80 eğitim (17.276) ve %20 test (4.320) olarak ayrıldı. Modeller 19 özellik kullanıyor.
5. Linear Regression için özellikler `StandardScaler` ile ölçeklendi. Ağaç tabanlı modeller ölçekleme gerektirmez.

## Modeller

- **Linear Regression:** Fiyatı özelliklerin ağırlıklı toplamı olarak hesaplar. Karşılaştırma için temel modeldir.
- **Random Forest:** Çok sayıda karar ağacı kurar ve tahminlerinin ortalamasını alır.
- **XGBoost:** Ağaçları sırayla kurar. Her yeni ağaç, öncekilerin hatasını düzeltmeye çalışır.

## Hiperparametre optimizasyonu

Random Forest ve XGBoost için 5 katlı çapraz doğrulamayla `RandomizedSearchCV` kullanıldı.

| Model | Denenen kombinasyon | En iyi değerler |
|---|---|---|
| Random Forest | 15 | `n_estimators=400`, `max_depth=30`, `min_samples_split=5`, `max_features=0.5` |
| XGBoost | 20 | `n_estimators=1000`, `max_depth=7`, `learning_rate=0.01`, `subsample=0.7`, `colsample_bytree=0.7` |

## Sonuçlar

Test verisindeki sonuçlar (RMSE ve MAE dolar cinsinden):

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | 176.854 | 109.026 | 0,761 |
| Random Forest | 131.283 | 68.569 | 0,868 |
| Random Forest (optimize) | 131.373 | 68.546 | 0,868 |
| XGBoost | 131.006 | 66.555 | 0,869 |
| **XGBoost (optimize)** | **123.222** | **63.184** | **0,884** |

- En iyi sonucu optimize edilmiş XGBoost verdi ve web uygulamasında bu model kullanıldı.
- Linear Regression, fiyat ile özellikler arasındaki doğrusal olmayan ilişkileri yakalayamadığı için geride kaldı.
- Optimizasyon XGBoost'u iyileştirdi, Random Forest'ı ise neredeyse hiç değiştirmedi.
- XGBoost için en önemli özellikler `grade`, `lat` ve `sqft_living` oldu.
- Çok pahalı evlerde hata büyüyor, çünkü veri setinde bu evlerden az var.

## Web uygulaması

Uygulama Streamlit ile geliştirildi. Kullanıcı bölgeyi ve evin özelliklerini girer, uygulama şunları gösterir:

- Tahmini satış fiyatı ve olası fiyat aralığı
- Bölgenin medyan fiyatıyla karşılaştırma
- Fiyatı artıran ve düşüren özellikler (SHAP değerleri)
- Evin harita üzerindeki konumu
- Modellerin karşılaştırması ("Model hakkında" sekmesi)

**Fiyat tahmini sekmesi**

![Fiyat tahmini sekmesi: form, tahmini fiyat ve fiyatı etkileyen özellikler](images/tahmin.png)

**Model hakkında sekmesi**

![Model hakkında sekmesi: modellerin hata karşılaştırması](images/model.png)

## Kurulum

Python 3.12 veya üzeri gereklidir.

```bash
git clone https://github.com/Esmaa22/king-county-house-price.git
cd king-county-house-price
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Windows'ta sanal ortamı açmak için `venv\Scripts\activate` kullanın.

## Uygulamayı çalıştırma

```bash
streamlit run app/app.py
```

Uygulama tarayıcıda `http://localhost:8501` adresinde açılır. Eğitilmiş model repoda olduğu için veri setini indirmek gerekmez.

## Notebook'ları çalıştırma

1. Proje klasöründe `data/` adlı bir klasör oluşturun.
2. Kaggle'dan indirdiğiniz `kc_house_data.csv` dosyasını bu klasöre koyun.
3. `jupyter notebook` komutunu çalıştırın. Önce `01_eda.ipynb`, sonra `02_model.ipynb` dosyasını açın.

## Proje yapısı

```
├── app/
│   ├── app.py                 # Streamlit uygulaması
│   ├── bolgeler.csv           # Bölge özetleri
│   └── bolgeleri_hazirla.py   # Bölge özetlerini üreten kod
├── models/
│   ├── xgb_model.pkl          # Eğitilmiş model
│   └── features.pkl           # Özelliklerin sırası
├── notebooks/
│   ├── 01_eda.ipynb           # Keşifsel veri analizi
│   └── 02_model.ipynb         # Ön işleme ve modelleme
├── images/                    # README görselleri
├── .streamlit/config.toml     # Uygulama ayarları
├── proje_raporu.pdf           # Proje raporu
├── requirements.txt
└── README.md
```

## Sınırlar

- Model yalnızca 2014–2015 King County satışlarını bilir. Güncel fiyatları veya başka bölgeleri tahmin etmek için uygun değildir.
- Uygulamada konum için bölge merkezi, komşu evler için yaklaşık değerler kullanılır. Bu yüzden ortalama hata yaklaşık 63 bin dolardan 71 bin dolara çıkar.

## Geliştiren

Esma Mutlu