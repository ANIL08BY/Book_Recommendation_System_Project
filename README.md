# 📚 Kitap Öneri Sistemi (Book Recommendation System)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://anil-book-recommendation-system.streamlit.app/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/Anl08By/Book_Recommendation_System_Project/tree/main)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/ANIL08BY/Book_Recommendation_System_Project)

Bu proje, **BookCrossing** veri setindeki okuyucu-kitap etkileşimlerini ve açık puanlama (*explicit ratings*) verilerini kullanarak hem yeni kullanıcılara (*cold-start*) hem de belirli bir kitabı beğenen okuyuculara kişiselleştirilmiş tavsiyeler sunan uçtan uca bir **Kitap Öneri Sistemi** uygulamasıdır.

---

## 🔗 Canlı Bağlantılar

- 🚀 **Canlı Uygulama (Streamlit):** [https://anil-book-recommendation-system.streamlit.app/](https://anil-book-recommendation-system.streamlit.app/)
- 🤗 **Eğitilmiş Modeller ve Matrisler (Hugging Face):** [https://huggingface.co/Anl08By/Book_Recommendation_System_Project/tree/main](https://huggingface.co/Anl08By/Book_Recommendation_System_Project/tree/main)
- 💻 **Kaynak Kodlar (GitHub):** [https://github.com/ANIL08BY/Book_Recommendation_System_Project](https://github.com/ANIL08BY/Book_Recommendation_System_Project)

---

## 🎯 Projenin Amacı ve Kapsamı

Okuyucuların yüz binlerce kitap arasından ilgi alanlarına en uygun eserleri keşfetmesini kolaylaştırmak amacıyla dört farklı öneri yaklaşımı bir arada kurgulanmıştır:

1. **Popülerlik Tabanlı Öneri (Popularity-Based):** Yeni gelen ve geçmiş okuma verisi bulunmayan kullanıcılar için toplam oy sayısı, ortalama puan ve popülerlik payına göre en çok ilgi gören kitapları sıralar.
2. **Öğe Tabanlı İşbirlikçi Filtreleme — KNN (`NearestNeighbors`):** Kitap-kullanıcı puan matrisi üzerinde **Kosinüs Mesafesi (`cosine`)** kullanarak seçilen kitaba okur kitlesi açısından en yakın komşu kitapları bulur.
3. **Matris Ayrıştırma (`TruncatedSVD`):** Seyrek (*sparse*) kitap-kullanıcı matrisini gizli faktör uzayına (*latent space*) indirgeyerek gürültüden arındırılmış kosinüs benzerliği üzerinden öneriler üretir.
4. **Okuyucu Puan Korelasyonu (`Pearson / corrwith`):** En az belirli sayıda ortak okuyucu eşiğini sağlayan kitaplar arasında puanlama eğilimi korelasyonunu hesaplar.

---

## 🛠️ Veri Ön İşleme ve Metodoloji

- **Veri Temizliği ve Tip Uyumlaştırma:** `Books`, `Users` ve `Ratings` tablolarındaki `user_id` ve `ISBN` anahtarları standartlaştırılmış; hatalı basım yılları ve uç yaş değerleri medyan/mantıksal sınırlarla iyileştirilmiştir.
- **Seyreklik (Sparsity) Azaltma:** İstatistiksel olarak anlamlı birliktelikler yakalamak adına yalnızca açık puanlamalar (`rating > 0`) ve yeterli etkileşim hacmine sahip aktif kullanıcılar ile popüler kitaplar modellenmiştir.
- **Bulut Entegrasyonu:** Büyük boyutlu pivot matrisler ve eğitilmiş modeller Hugging Face Hub üzerinde barındırılmakta, Streamlit uygulaması açılışta `huggingface_hub` aracılığıyla modelleri önbelleğe (`@st.cache_resource`) alarak hızlı çıkarım yapmaktadır.

---

## 📂 Proje Dosya Yapısı

```text
Book_Recommendation_System_Project/
├── app.py                              # Streamlit web uygulaması (Hugging Face entegreli)
├── Book_Recommendation_System.ipynb    # EDA, veri ön işleme ve model eğitim süreci
├── requirements.txt                    # Gerekli Python kütüphaneleri
├── .gitignore                          # Git takip dışı dosya kuralları
└── README.md                           # Proje dokümantasyonu
```

### 🤗 Hugging Face Üzerinde Barındırılan Model Dosyaları
- `popularity_books.joblib`: Popülerlik sıralaması ve özet istatistik tablosu
- `knn_book_model.joblib`: Kosinüs mesafesiyle eğitilmiş KNN modeli
- `book_latent_factors.joblib`: `TruncatedSVD` gizli faktör matrisi
- `book_user_matrix.pkl`: Kitap × Kullanıcı etkileşim matrisi
- `user_book_matrix.pkl`: Korelasyon analizi için Kullanıcı × Kitap matrisi

---

## ⚙️ Yerel Kurulum ve Çalıştırma

Projeyi kendi bilgisayarınızda çalıştırmak için aşağıdaki adımları izleyebilirsiniz:

```bash
# 1. Repoyu klonlayın
git clone https://github.com/ANIL08BY/Book_Recommendation_System_Project.git
cd Book_Recommendation_System_Project

# 2. Bağımlılıkları yükleyin
pip install -r requirements.txt

# 3. Streamlit uygulamasını başlatın
streamlit run app.py
```

---

## 🧰 Kullanılan Teknolojiler

- **Dil:** Python 3.12+
- **Veri Analizi ve Matris İşlemleri:** `pandas`, `numpy`, `scipy`
- **Makine Öğrenmesi:** `scikit-learn` (`NearestNeighbors`, `TruncatedSVD`, `cosine_similarity`)
- **Model Serileştirme ve Dağıtım:** `joblib`, `huggingface-hub`, `streamlit`