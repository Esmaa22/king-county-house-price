"""Posta kodu bölgelerinin özetini çıkarır ve app/bolgeler.csv dosyasına yazar.

Kaggle verisi GitHub'a yüklenmediği için web uygulaması büyük CSV'yi değil,
bu küçük özet dosyayı okur. Bir kez çalıştırmak yeterlidir:

    python app/bolgeleri_hazirla.py
"""
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parents[1]

SEHIRLER = {
    "Auburn": [98001, 98002, 98092],
    "Bellevue": [98004, 98005, 98006, 98007, 98008],
    "Black Diamond": [98010],
    "Bothell": [98011],
    "Burien": [98148, 98166],
    "Carnation": [98014],
    "Des Moines": [98198],
    "Duvall": [98019],
    "Enumclaw": [98022],
    "Fall City": [98024],
    "Federal Way": [98003, 98023],
    "Issaquah": [98027, 98029],
    "Kenmore": [98028],
    "Kent": [98030, 98031, 98032, 98042],
    "Kirkland": [98033, 98034],
    "Maple Valley": [98038],
    "Medina": [98039],
    "Mercer Island": [98040],
    "North Bend": [98045],
    "Redmond": [98052, 98053],
    "Renton": [98055, 98056, 98058, 98059],
    "Sammamish": [98074, 98075],
    "SeaTac": [98188],
    "Shoreline": [98155],
    "Snoqualmie": [98065],
    "Vashon": [98070],
    "Woodinville": [98072, 98077],
}
posta_kodu_sehir = {kod: sehir for sehir, kodlar in SEHIRLER.items() for kod in kodlar}

df = pd.read_csv(KOK / "data" / "kc_house_data.csv")

# Notebook'taki temizlik adımının aynısı
df = df[(df["bedrooms"] > 0) & (df["bedrooms"] < 30) & (df["bathrooms"] > 0)]
df = df.drop_duplicates()

bolgeler = df.groupby("zipcode").agg(
    ev_sayisi=("price", "size"),
    medyan_fiyat=("price", "median"),
    lat=("lat", "median"),
    lat_min=("lat", "min"),
    lat_max=("lat", "max"),
    long=("long", "median"),
    long_min=("long", "min"),
    long_max=("long", "max"),
    sqft_living15=("sqft_living15", "median"),
    sqft_lot15=("sqft_lot15", "median"),
).reset_index()

# Listede olmayan 981xx kodları Seattle'a aittir
bolgeler.insert(1, "sehir", bolgeler["zipcode"].map(posta_kodu_sehir).fillna("Seattle"))
bolgeler = bolgeler.sort_values(["sehir", "zipcode"])

bolgeler.to_csv(KOK / "app" / "bolgeler.csv", index=False)
print(f"{len(bolgeler)} bölge app/bolgeler.csv dosyasına yazıldı.")
