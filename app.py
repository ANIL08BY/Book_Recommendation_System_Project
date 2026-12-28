import joblib
import numpy as np
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download
from sklearn.metrics.pairwise import cosine_similarity

# Sayfa yapılandırması
st.set_page_config(
    page_title="Kitap Öneri Sistemi",
    page_icon="📚",
    layout="wide"
)

REPO_ID = "Anl08By/Book_Recommendation_System_Project"
SUBFOLDER = "saved_models_books"


def hf_dosya_indir(dosya_adi):
    """Dosyayı Hugging Face ana dizininden veya alt klasörden indirir."""
    try:
        return hf_hub_download(repo_id=REPO_ID, filename=dosya_adi)
    except Exception:
        return hf_hub_download(repo_id=REPO_ID, filename=f"{SUBFOLDER}/{dosya_adi}")


@st.cache_resource(show_spinner="Modeller ve kitap matrisleri Hugging Face üzerinden yükleniyor...")
def modelleri_yukle():
    pm = joblib.load(hf_dosya_indir("popularity_books.joblib"))
    knn_kitap = joblib.load(hf_dosya_indir("knn_book_model.joblib"))
    kitap_latent = joblib.load(hf_dosya_indir("book_latent_factors.joblib"))
    kitap_matrisi = pd.read_pickle(hf_dosya_indir("book_user_matrix.pkl"))
    mf = pd.read_pickle(hf_dosya_indir("user_book_matrix.pkl"))

    # Başlık -> Yazar eşleme sözlüğü
    pop_duz = pm.reset_index()
    yazar_sozluk = dict(zip(pop_duz["title"], pop_duz["author"]))
    return pm, knn_kitap, kitap_latent, kitap_matrisi, mf, yazar_sozluk


st.title("📚 Kitap Öneri Sistemi (Book Recommendation System)")
st.markdown(
    "BookCrossing açık puanlama verileri kullanılarak eğitilen **Popülerlik**, "
    "**KNN (Kosinüs Mesafesi)** ve **Matrix Factorization (`TruncatedSVD` & Korelasyon)** "
    "tabanlı kitap tavsiye uygulaması."
)

pm, knn_kitap, kitap_latent, kitap_matrisi, mf, yazar_sozluk = modelleri_yukle()

# Yan menü ayarları
st.sidebar.header("⚙️ Öneri Ayarları")
oneri_sayisi = st.sidebar.slider("Önerilecek Kitap Sayısı", min_value=5, max_value=20, value=5)
kitap_listesi = sorted(list(kitap_matrisi.index))
varsayilan_idx = kitap_listesi.index("The Da Vinci Code") if "The Da Vinci Code" in kitap_listesi else 0

tab1, tab2, tab3 = st.tabs([
    "🔥 En Popüler Kitaplar",
    "🤝 Benzer Kitap Öner (KNN & SVD)",
    "📊 Okuyucu Korelasyonu (corrwith)"
])

with tab1:
    st.subheader("Genel Okuyucu Beğenisine Göre En Popüler Kitaplar")
    top_n = st.slider("Listelenecek Popüler Kitap Sayısı", min_value=5, max_value=50, value=10)
    pop_tablo = pm.sort_values(by="rank", ascending=True).head(top_n).reset_index()
    pop_tablo.columns = [
        "Kitap Adı", "Yazar", "Oy Sayısı", "Toplam Puan",
        "Ortalama Puan", "Popülerlik Payı (%)", "Sıra"
    ]
    pop_tablo["Ortalama Puan"] = pop_tablo["Ortalama Puan"].round(2)
    pop_tablo["Popülerlik Payı (%)"] = pop_tablo["Popülerlik Payı (%)"].round(4)
    pop_tablo["Sıra"] = pop_tablo["Sıra"].astype(int)
    st.dataframe(pop_tablo, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Seçilen Kitaba Göre Kişiselleştirilmiş Öneriler")
    secilen_kitap = st.selectbox("Beğendiğiniz bir kitabı seçin:", kitap_listesi, index=varsayilan_idx)
    st.caption(f"**Yazar:** {yazar_sozluk.get(secilen_kitap, 'Bilinmiyor')}")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 📌 KNN (NearestNeighbors - Kosinüs)")
        idx = kitap_matrisi.index.get_loc(secilen_kitap)
        n_komsu = min(oneri_sayisi + 1, len(kitap_matrisi))
        mesafeler, indeksler = knn_kitap.kneighbors([kitap_matrisi.iloc[idx].values], n_neighbors=n_komsu)

        onerilen_basliklar = kitap_matrisi.index[indeksler[0][1:]]
        knn_df = pd.DataFrame({
            "Önerilen Kitap": onerilen_basliklar,
            "Yazar": [yazar_sozluk.get(k, "-") for k in onerilen_basliklar],
            "Benzerlik Skoru": np.round(1 - mesafeler[0][1:], 4),
            "Kosinüs Mesafesi": np.round(mesafeler[0][1:], 4)
        })
        st.dataframe(knn_df, use_container_width=True, hide_index=True)

    with col2:
        st.markdown("#### 🧠 Matrix Factorization (TruncatedSVD)")
        benzerlikler = cosine_similarity([kitap_latent[idx]], kitap_latent)[0]
        en_yakin_idx = np.argsort(benzerlikler)[::-1][1 : oneri_sayisi + 1]
        svd_basliklar = kitap_matrisi.index[en_yakin_idx]

        svd_df = pd.DataFrame({
            "Önerilen Kitap": svd_basliklar,
            "Yazar": [yazar_sozluk.get(k, "-") for k in svd_basliklar],
            "SVD Gizli Uzay Benzerliği": np.round(benzerlikler[en_yakin_idx], 4)
        })
        st.dataframe(svd_df, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Ortak Okuyucu Puan Korelasyonu (Pearson)")
    secilen_kor_kitap = st.selectbox(
        "Korelasyon analizi için kitap seçin:",
        kitap_listesi,
        index=varsayilan_idx,
        key="kor_kitap"
    )
    min_ortak = st.slider("Minimum Ortak Okuyucu Sayısı", min_value=5, max_value=30, value=10)

    swr = mf[secilen_kor_kitap]
    ortak_okur_sayisi = mf.notna().T.dot(swr.notna().astype(int))
    aday_kitaplar = ortak_okur_sayisi[ortak_okur_sayisi >= min_ortak].index

    if len(aday_kitaplar) <= 1:
        st.warning("Bu eşik değerinde yeterli ortak okuyucuya sahip kitap bulunamadı. Eşiği düşürerek tekrar deneyin.")
    else:
        sm = mf[aday_kitaplar].corrwith(swr).dropna()
        sm = sm.drop(labels=[secilen_kor_kitap], errors="ignore")
        kor_df = pd.DataFrame({
            "Önerilen Kitap": sm.index,
            "Yazar": [yazar_sozluk.get(k, "-") for k in sm.index],
            "Pearson Korelasyonu": sm.values.round(4),
            "Ortak Okuyucu": ortak_okur_sayisi.loc[sm.index].values
        }).sort_values("Pearson Korelasyonu", ascending=False).head(oneri_sayisi)
        st.dataframe(kor_df, use_container_width=True, hide_index=True)
