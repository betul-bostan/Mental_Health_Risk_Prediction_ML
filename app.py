import streamlit as st
import joblib
import pandas as pd
import numpy as np

# ======================================================
# 0) Varsayılan feature listesi (bundle'da yoksa kullanılır)
# ======================================================
DEFAULT_FEATURES = [
    'Days_Indoors_num',
    'Mood_Swings_num',
    'Gender',
    'Country',
    'Occupation',
    'self_employed',
    'family_history',
    'Growing_Stress',
    'Changes_Habits',
    'Mental_Health_History',
    'Coping_Struggles',
    'Work_Interest',
    'Social_Weakness',
    'mental_health_interview',
    'care_options'
]

# ======================================================
# 1) Türkçe seçenekler + mapping
# ======================================================
GUN_SECENEKLERI = ["1-14 gün", "15-30 gün", "31-60 gün", "2 aydan fazla"]
GUN_MAP = {"1-14 gün": 1, "15-30 gün": 2, "31-60 gün": 3, "2 aydan fazla": 4}

RUH_HALI_SECENEKLERI = ["Düşük", "Orta", "Yüksek"]
RUH_HALI_MAP = {"Düşük": 0, "Orta": 1, "Yüksek": 2}

CINSIYET_SECENEKLERI = ["Kadın", "Erkek", "Diğer"]
CINSIYET_MAP = {"Kadın": "Female", "Erkek": "Male", "Diğer": "Other"}

EVET_HAYIR = ["Evet", "Hayır"]
EVET_HAYIR_MAP = {"Evet": "Yes", "Hayır": "No"}

GORUSME_SECENEKLERI = ["Evet", "Hayır", "Belki"]
GORUSME_MAP = {"Evet": "Yes", "Hayır": "No", "Belki": "Maybe"}

DESTEK_SECENEKLERI = ["Var", "Yok", "Emin değilim"]
DESTEK_MAP = {"Var": "Yes", "Yok": "No", "Emin değilim": "Not sure"}

MESLEK_SECENEKLERI = ["Öğrenci", "Kurumsal", "Sağlık", "İşletme", "Diğer"]
MESLEK_MAP = {
    "Öğrenci": "Student",
    "Kurumsal": "Corporate",
    "Sağlık": "Healthcare",
    "İşletme": "Business",
    "Diğer": "Other"
}

# ======================================================
# 2) Bundle yükleme
# ======================================================
@st.cache_resource
def load_bundle(path: str = "best_model_bundle.joblib"):
    bundle = joblib.load(path)
    if not isinstance(bundle, dict):
        raise ValueError("Model dosyası (bundle) dict formatında değil.")
    if "model" not in bundle:
        raise KeyError("Bundle içinde 'model' anahtarı yok.")
    model = bundle["model"]
    threshold = float(bundle.get("threshold", 0.5))  # artık karar için değil, bilgi amaçlı göstereceğiz
    features = bundle.get("features", DEFAULT_FEATURES)
    return model, threshold, features

def get_final_estimator(pipeline_or_model):
    if hasattr(pipeline_or_model, "steps"):
        return pipeline_or_model.steps[-1][1]
    return pipeline_or_model

def get_positive_proba_class1(model, X_df):
    """
    Bu projede hedefin 0/1 olduğu kesinleşti (sende classes_ = [0,1]).
    Dolayısıyla "risk olasılığı" = P(class=1) alıyoruz.
    """
    if not hasattr(model, "predict_proba"):
        if hasattr(model, "decision_function"):
            scores = model.decision_function(X_df)
            return 1 / (1 + np.exp(-scores))
        return model.predict(X_df).astype(float)

    proba = model.predict_proba(X_df)
    final_est = get_final_estimator(model)
    classes = getattr(final_est, "classes_", None)

    # classes_ yoksa varsayılan: [:,1]
    if classes is None:
        return proba[:, 1]

    classes = list(classes)
    # class=1 hangi index'te?
    if 1 in classes:
        idx = classes.index(1)
    else:
        idx = 1 if len(classes) > 1 else 0

    return proba[:, idx]

# ======================================================
# 3) Risk bandı (senin istediğin "50 ortadır" mantığı)
# ======================================================
LOW_MAX = 0.40     # <40% düşük risk
MID_MAX = 0.60     # 40-60% orta risk
# >60% yüksek risk

def risk_band(p):
    if p < LOW_MAX:
        return "DÜŞÜK RİSK", "🟢", "Bu bireyde mental sağlık riski düşük görünüyor."
    elif p < MID_MAX:
        return "ORTA RİSK", "🟡", "Bu birey orta risk grubunda. Takip/izlem önerilebilir."
    else:
        return "YÜKSEK RİSK", "🔴", "Bu bireyde mental sağlık riski yüksek olabilir."

# ======================================================
# 4) Sayfa ayarları
# ======================================================
st.set_page_config(page_title="Mental Sağlık Riski Tahmini", layout="centered")
st.title("🧠 Mental Sağlık Riski Tahmini (Düşük / Orta / Yüksek)")
st.caption("Sonuçlar % risk + risk bandı olarak gösterilir (sunum için daha uygun).")

# ======================================================
# 5) Modeli yükle
# ======================================================
try:
    model, THR, FEATURES = load_bundle()
    st.success("✅ Model başarıyla yüklendi.")
except Exception as e:
    st.error("❌ Model yüklenemedi. 'best_model_bundle.joblib' kontrol et.")
    st.exception(e)
    st.stop()

# Ülke inputunu kaldırıyoruz, arkada sabit tutuyoruz
SABIT_ULKE = "United States"

with st.expander("ℹ️ Bilgi"):
    st.write("**Ülke girişi kapalı** (kullanıcıdan alınmaz). Arkada sabit değer kullanılır:", SABIT_ULKE)
    st.write("**Eski threshold** (model eğitiminden):", THR)
    st.write("**Risk bandı sınırları:**")
    st.write(f"- Düşük risk: < %{LOW_MAX*100:.0f}")
    st.write(f"- Orta risk: %{LOW_MAX*100:.0f} – %{MID_MAX*100:.0f}")
    st.write(f"- Yüksek risk: > %{MID_MAX*100:.0f}")

# ======================================================
# 6) Form
# ======================================================
with st.form("form"):
    st.subheader("📌 Bilgileri Gir")

    col1, col2 = st.columns(2)

    with col1:
        cinsiyet_tr = st.selectbox("Cinsiyet", CINSIYET_SECENEKLERI)
        meslek_tr = st.selectbox("Meslek", MESLEK_SECENEKLERI)
        serbest_tr = st.selectbox("Serbest çalışan mısın?", EVET_HAYIR)
        aile_tr = st.selectbox("Ailede mental sağlık öyküsü var mı?", EVET_HAYIR)
        gun_tr = st.selectbox("Kapalı alanda geçirilen süre", GUN_SECENEKLERI)
        ruh_tr = st.selectbox("Ruh hali dalgalanması", RUH_HALI_SECENEKLERI)

    with col2:
        stres_tr = st.selectbox("Artan stres var mı?", EVET_HAYIR)
        aliskanlik_tr = st.selectbox("Alışkanlıklarda değişim var mı?", EVET_HAYIR)
        gecmis_tr = st.selectbox("Mental sağlık geçmişi var mı?", EVET_HAYIR)
        basa_tr = st.selectbox("Başa çıkma zorluğu var mı?", EVET_HAYIR)
        is_ilgisi_tr = st.selectbox("İş/okul ilgisi azaldı mı?", EVET_HAYIR)
        sosyal_tr = st.selectbox("Sosyal zayıflık hissi var mı?", EVET_HAYIR)
        gorusme_tr = st.selectbox("Mental sağlık görüşmesine girer misin?", GORUSME_SECENEKLERI)
        destek_tr = st.selectbox("Bakım / destek seçenekleri var mı?", DESTEK_SECENEKLERI)

    tahmin_btn = st.form_submit_button("🔍 Tahmin Et")

# ======================================================
# 7) Tahmin
# ======================================================
if tahmin_btn:
    try:
        row = {
            "Days_Indoors_num": GUN_MAP[gun_tr],
            "Mood_Swings_num": RUH_HALI_MAP[ruh_tr],
            "Gender": CINSIYET_MAP[cinsiyet_tr],
            "Country": SABIT_ULKE,
            "Occupation": MESLEK_MAP[meslek_tr],
            "self_employed": EVET_HAYIR_MAP[serbest_tr],
            "family_history": EVET_HAYIR_MAP[aile_tr],
            "Growing_Stress": EVET_HAYIR_MAP[stres_tr],
            "Changes_Habits": EVET_HAYIR_MAP[aliskanlik_tr],
            "Mental_Health_History": EVET_HAYIR_MAP[gecmis_tr],
            "Coping_Struggles": EVET_HAYIR_MAP[basa_tr],
            "Work_Interest": EVET_HAYIR_MAP[is_ilgisi_tr],
            "Social_Weakness": EVET_HAYIR_MAP[sosyal_tr],
            "mental_health_interview": GORUSME_MAP[gorusme_tr],
            "care_options": DESTEK_MAP[destek_tr]
        }

        X_input = pd.DataFrame([row])

        eksikler = [c for c in FEATURES if c not in X_input.columns]
        if eksikler:
            raise ValueError(f"Girdide eksik sütun var: {eksikler}")

        X_input = X_input[FEATURES]

        p1 = float(get_positive_proba_class1(model, X_input)[0])  # P(class=1)
        yuzde = p1 * 100.0

        seviye, ikon, aciklama = risk_band(p1)

        st.subheader("✅ Sonuç")
        st.write(f"**Mental Sağlık Riski Olasılığı:** **%{yuzde:.1f}**")
        st.write(f"**Risk Seviyesi:** {ikon} **{seviye}**")
        st.progress(min(max(p1, 0.0), 1.0))

        if seviye == "DÜŞÜK RİSK":
            st.success(f"{ikon} Sonuç: **{seviye}**\n\n{aciklama}")
        elif seviye == "ORTA RİSK":
            st.warning(f"{ikon} Sonuç: **{seviye}**\n\n{aciklama}")
        else:
            st.error(f"{ikon} Sonuç: **{seviye}**\n\n{aciklama}")

        with st.expander("🔎 Girdi (modelin gördüğü format)"):
            st.dataframe(X_input)

        with st.expander("🔧 Tanılama"):
            final_est = get_final_estimator(model)
            st.write("Model classes_ sırası:", getattr(final_est, "classes_", None))
            st.write("Not: Bu app 'risk olasılığı' olarak P(class=1) kullanır.")

    except Exception as e:
        st.error("❌ Tahmin sırasında hata oluştu.")
        st.exception(e)
