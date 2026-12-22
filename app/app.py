"""King County ev fiyatı tahmin uygulaması.

Proje ana klasöründe çalıştırılır:  streamlit run app/app.py
"""
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

KOK = Path(__file__).resolve().parents[1]

# Veri setindeki satışlar 2014-2015 yıllarına ait; ev yaşı 2015'e göre hesaplanır
REFERANS_YIL = 2015

# Test evlerinin %80'inde gerçek fiyat / tahmin oranı bu iki sayının arasında (konum bölge merkezi alınarak)
ALT_ORAN, UST_ORAN = 0.82, 1.22

MAVI, KIRMIZI, GRI = "#2a78d6", "#e34948", "#b5b4ae"

# notebooks/02_model.ipynb içindeki test sonuçları
MODEL_SONUCLARI = pd.DataFrame(
    [
        ("Linear Regression", 176_854, 109_026, 0.761),
        ("Random Forest", 131_283, 68_569, 0.868),
        ("Random Forest (optimize)", 131_373, 68_546, 0.868),
        ("XGBoost", 131_006, 66_555, 0.869),
        ("XGBoost (optimize)", 123_222, 63_184, 0.884),
    ],
    columns=["Model", "RMSE ($)", "MAE ($)", "R²"],
)

# Açıklama grafiğinde birbirine yakın özellikler tek başlıkta toplanır
OZELLIK_GRUPLARI = {
    "Konum": ["lat", "long"],
    "Evin büyüklüğü": ["sqft_living", "sqft_above", "sqft_basement", "has_basement"],
    "Yapı kalitesi": ["grade"],
    "Durum": ["condition"],
    "Manzara ve su kenarı": ["view", "waterfront"],
    "Yaş ve yenileme": ["yr_built", "house_age", "is_renovated"],
    "Oda, banyo, kat": ["bedrooms", "bathrooms", "floors"],
    "Arsa": ["sqft_lot"],
    "Komşu evler": ["sqft_living15", "sqft_lot15"],
}

DURUM = {1: "1 · Kötü", 2: "2 · Zayıf", 3: "3 · Orta", 4: "4 · İyi", 5: "5 · Çok iyi"}
MANZARA = {0: "0 · Yok", 1: "1 · Zayıf", 2: "2 · Orta", 3: "3 · İyi", 4: "4 · Mükemmel"}


# ---------- Yükleme ----------
# cache: dosyalar her tıklamada değil, yalnızca ilk açılışta okunur
@st.cache_resource
def modeli_yukle():
    model = joblib.load(KOK / "models" / "xgb_model.pkl")
    ozellikler = joblib.load(KOK / "models" / "features.pkl")
    return model, ozellikler


@st.cache_data
def bolgeleri_yukle():
    return pd.read_csv(KOK / "app" / "bolgeler.csv").set_index("zipcode")


# ---------- Hesaplama ----------
def fiyat_tahmin_et(model, X):
    """Model log(1 + fiyat) tahmin eder; expm1 sonucu dolara çevirir."""
    return float(np.expm1(model.predict(X)[0]))


def etkileri_hesapla(model, X):
    """Her özellik grubunun bu evin tahminine yüzde etkisini (SHAP) döndürür."""
    katkilar = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0]
    # Son değer modelin ortalama tahminidir, özelliklere ait değildir
    katkilar = pd.Series(katkilar[:-1], index=X.columns)
    satirlar = []
    for grup, sutunlar in OZELLIK_GRUPLARI.items():
        # Katkılar log ölçeğinde toplanır, expm1 bunu yüzde değişime çevirir
        yuzde = np.expm1(katkilar[sutunlar].sum()) * 100
        satirlar.append({"Özellik": grup, "Etki (%)": round(float(yuzde), 1)})
    return pd.DataFrame(satirlar)


# ---------- Grafikler ----------
def etki_grafigi(etkiler):
    veri = etkiler.sort_values("Etki (%)", ascending=False)
    veri = veri.assign(
        Yön=np.where(veri["Etki (%)"] >= 0, "Artırıyor", "Düşürüyor"),
        Etiket=veri["Etki (%)"].map(lambda e: f"{e:+.1f}%"),
    )
    # Etiketlerin sığması için eksenin iki yanında boşluk bırakılır
    pay = max(10, (veri["Etki (%)"].max() - veri["Etki (%)"].min()) * 0.12)
    sinir = [min(0, veri["Etki (%)"].min()) - pay, max(0, veri["Etki (%)"].max()) + pay]
    temel = alt.Chart(veri).encode(
        y=alt.Y("Özellik:N", sort=list(veri["Özellik"]), title=None,
                axis=alt.Axis(labelLimit=200)),
        x=alt.X("Etki (%):Q", title="Tahmine etkisi (%)", scale=alt.Scale(domain=sinir, nice=False)),
        tooltip=["Özellik", "Yön", "Etiket"],
    )
    cubuk = temel.mark_bar(size=18, cornerRadiusEnd=4).encode(
        color=alt.Color("Yön:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Artırıyor", "Düşürüyor"], range=[MAVI, KIRMIZI])),
    )
    arti = temel.transform_filter("datum['Etki (%)'] >= 0").mark_text(align="left", dx=5)
    eksi = temel.transform_filter("datum['Etki (%)'] < 0").mark_text(align="right", dx=-5)
    return (cubuk + arti.encode(text="Etiket:N") + eksi.encode(text="Etiket:N")).properties(height=310)


def model_grafigi():
    temel = alt.Chart(MODEL_SONUCLARI).encode(
        y=alt.Y("Model:N", sort="x", title=None, axis=alt.Axis(labelLimit=200)),
        x=alt.X("MAE ($):Q", title="Ortalama hata, MAE ($)", scale=alt.Scale(domain=[0, 125_000])),
        tooltip=["Model", alt.Tooltip("MAE ($):Q", format=",.0f"), "R²"],
    )
    cubuk = temel.mark_bar(size=20, cornerRadiusEnd=4).encode(
        color=alt.condition("datum.Model == 'XGBoost (optimize)'", alt.value(MAVI), alt.value(GRI))
    )
    etiket = temel.mark_text(align="left", dx=5).encode(text=alt.Text("MAE ($):Q", format=",.0f"))
    return (cubuk + etiket).properties(height=210)


# ---------- Sayfa ----------
st.set_page_config(page_title="King County Ev Fiyatı Tahmini", page_icon="🏠", layout="wide")

model, ozellikler = modeli_yukle()
bolgeler = bolgeleri_yukle()

st.title("🏠 King County Ev Fiyatı Tahmini")
st.write("Evin özelliklerini girin; makine öğrenmesi modeli satış fiyatını tahmin etsin. "
         "Değerleri değiştirdikçe sonuç kendiliğinden güncellenir.")

sekme_tahmin, sekme_model = st.tabs(["Fiyat tahmini", "Model hakkında"])

# Bu sekme önce yazılır: aşağıdaki st.stop() hatalı girişte onu gizlemesin
with sekme_model:
    st.subheader("Hangi model, neden?")
    st.write("Üç algoritma aynı eğitim ve test verisiyle karşılaştırıldı. Hiperparametre "
             "optimizasyonundan sonra en düşük hatayı **XGBoost** verdi, uygulama bu modeli kullanıyor.")
    g1, g2 = st.columns(2, gap="large")
    g1.altair_chart(model_grafigi(), width="stretch")
    g2.dataframe(MODEL_SONUCLARI.sort_values("MAE ($)"), hide_index=True, width="stretch",
                 column_config={"RMSE ($)": st.column_config.NumberColumn(format="localized"),
                                "MAE ($)": st.column_config.NumberColumn(format="localized"),
                                "R²": st.column_config.NumberColumn(format="%.3f")})
    st.markdown(
        "- **MAE:** tahminin gerçek fiyattan ortalama kaç dolar saptığı.\n"
        "- **RMSE:** MAE'ye benzer, büyük hataları daha çok cezalandırır.\n"
        "- **R²:** fiyattaki değişimin ne kadarını modelin açıkladığı (1'e yakın olması iyi)."
    )

    st.subheader("Tahmin nasıl yapılıyor?")
    st.markdown(
        "1. Formdaki bilgiler, modelin eğitimde gördüğü **19 özelliğe** dönüştürülür. "
        "Ev yaşı, bodrum var mı ve bodrum dışı alan gibi değerleri uygulama hesaplar.\n"
        "2. Model fiyatın **logaritmasını** tahmin eder, sonuç tekrar dolara çevrilir.\n"
        "3. Tahminin yanında, test setindeki hatalardan hesaplanan olası aralık gösterilir."
    )

    st.subheader("Sınırlar")
    st.markdown(
        "- Model yalnızca King County'deki (Washington, ABD) 2014-2015 satışlarını biliyor; "
        "bugünkü fiyatları veya başka bölgeleri tahmin edemez.\n"
        "- Komşu evlerin büyüklüğü kullanıcıdan istenmiyor, bölge medyanından yaklaşık hesaplanıyor. "
        "Konum da bölge merkezi alınırsa ortalama hata 63 binden yaklaşık 71 bin dolara çıkıyor.\n"
        "- Çok pahalı evlerde hata büyüyor, çünkü veri setinde bu evlerden az var."
    )
    st.caption("Veri: [Kaggle, House Sales in King County]"
               "(https://www.kaggle.com/datasets/harlfoxem/housesalesprediction), 21.613 satış.")

with sekme_tahmin:
    form, sonuc = st.columns([1, 1], gap="large")

    # 1) Kullanıcıdan bilgileri al
    with form:
        st.subheader("Konum")
        kod = st.selectbox(
            "Bölge (şehir ve posta kodu)", bolgeler.index,
            index=bolgeler.index.get_loc(98103),
            format_func=lambda k: f"{bolgeler.loc[k, 'sehir']} · {k}",
        )
        bolge = bolgeler.loc[kod]
        with st.expander("Konumu bölge içinde ayarla"):
            # key posta kodunu içerir: bölge değişince sürgüler yeni bölgenin merkezine döner
            lat = st.slider("Enlem", float(bolge.lat_min), float(bolge.lat_max), float(bolge.lat),
                            step=0.001, format="%.3f", key=f"lat_{kod}")
            long = st.slider("Boylam", float(bolge.long_min), float(bolge.long_max), float(bolge.long),
                             step=0.001, format="%.3f", key=f"long_{kod}")

        st.subheader("Büyüklük")
        s1, s2 = st.columns(2)
        sqft_living = s1.number_input("Toplam yaşam alanı (sqft)", 300, 13500, 1900, step=50,
                                      help="Bodrum dahil. 1 m² yaklaşık 10,76 sqft eder.")
        s1.caption(f"≈ {sqft_living * 0.0929:,.0f} m²")
        sqft_basement = s2.number_input("Bunun bodrum kısmı (sqft)", 0, 4800, 0, step=50,
                                        help="Bodrum yoksa 0 bırakın.")
        s2.caption(f"≈ {sqft_basement * 0.0929:,.0f} m²")
        sqft_lot = s1.number_input("Arsa alanı (sqft)", 500, 1_650_000, 5000, step=250)
        s1.caption(f"≈ {sqft_lot * 0.0929:,.0f} m²")
        floors = s2.selectbox("Kat sayısı", [1.0, 1.5, 2.0, 2.5, 3.0, 3.5], index=1,
                              format_func=lambda k: f"{k:g}", help="1.5 ve 2.5: çatı katı gibi yarım kat")
        bedrooms = s1.number_input("Yatak odası", 1, 11, 3)
        bathrooms = s2.number_input("Banyo", 0.5, 8.0, 2.0, step=0.25,
                                    help="0.5: yalnızca tuvalet ve lavabo, 0.75: duşlu banyo")

        st.subheader("Kalite ve yaş")
        grade = st.slider("Yapı kalitesi (grade)", 1, 13, 7,
                          help="King County'nin inşaat ve tasarım puanı. 7 ortalama, 11 ve üstü lüks.")
        k1, k2 = st.columns(2)
        condition = k1.selectbox("Evin durumu", list(DURUM), index=2, format_func=DURUM.get)
        view = k2.selectbox("Manzara", list(MANZARA), format_func=MANZARA.get)
        yr_built = k1.number_input("Yapım yılı", 1900, REFERANS_YIL, 1975)
        is_renovated = k2.checkbox("Yenilenmiş")
        waterfront = k2.checkbox("Su kenarında")

    if sqft_living - sqft_basement < 290:
        sonuc.error("Bodrum dışındaki alan en az 290 sqft olmalı. Bodrum alanını küçültün.")
        st.stop()

    # 2) Modelin eğitimde gördüğü 19 özelliği oluştur
    girdi = {
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "sqft_living": sqft_living,
        "sqft_lot": sqft_lot,
        "floors": floors,
        "waterfront": int(waterfront),
        "view": view,
        "condition": condition,
        "grade": grade,
        "sqft_above": sqft_living - sqft_basement,
        "sqft_basement": sqft_basement,
        "yr_built": yr_built,
        "lat": lat,
        "long": long,
        # Kullanıcı komşu evleri bilemez: alan için evin kendisiyle bölge
        # medyanının ortalaması, arsa için bölge medyanı kullanılır
        "sqft_living15": (sqft_living + bolge.sqft_living15) / 2,
        "sqft_lot15": bolge.sqft_lot15,
        "house_age": REFERANS_YIL - yr_built,
        "is_renovated": int(is_renovated),
        "has_basement": int(sqft_basement > 0),
    }
    X = pd.DataFrame([girdi])[ozellikler]  # sütunlar eğitimdeki sırayla

    # 3) Tahmin et ve göster
    fiyat = fiyat_tahmin_et(model, X)
    fark = (fiyat / bolge.medyan_fiyat - 1) * 100

    with sonuc:
        with st.container(border=True):
            st.metric("Tahmini satış fiyatı", f"${fiyat:,.0f}",
                      delta=f"{fark:+.0f}% bölge medyanına göre", delta_color="off")
            st.write(f"Olası aralık: **\\${fiyat * ALT_ORAN:,.0f} – \\${fiyat * UST_ORAN:,.0f}**")
            st.caption("Test setindeki evlerin yaklaşık %80'inde gerçek fiyat bu genişlikte bir "
                       "aralığın içindeydi. Fiyatlar 2014-2015 piyasasına aittir.")
        if not 700 <= sqft_living <= 5000 or grade < 5 or grade > 11:
            st.warning("Veri setinde buna benzer az ev var, bu yüzden tahmin daha az güvenilir.")

        b1, b2, b3 = st.columns(3)
        b1.metric("Bölge medyanı", f"${bolge.medyan_fiyat / 1000:,.0f}K")
        b2.metric("Bölgedeki satış", f"{bolge.ev_sayisi:.0f}")
        b3.metric("Tahmin / sqft", f"${fiyat / sqft_living:,.0f}")

        st.subheader("Bu fiyatı ne belirledi?")
        st.altair_chart(etki_grafigi(etkileri_hesapla(model, X)), width="stretch")
        st.caption("Modelin ortalama tahminine göre her özellik grubunun fiyatı yüzde kaç "
                   "artırdığı veya düşürdüğü (SHAP değerleri).")

        st.map(pd.DataFrame({"lat": [lat], "lon": [long]}), zoom=10, height=260, size=250, color=MAVI)
