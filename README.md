# Agentic Campus: Agen Rekomendasi Jurusan untuk Siswa

Aplikasi web (Streamlit) berupa agen NLP yang membaca cerita minat siswa SMA dalam bahasa Indonesia, lalu merekomendasikan **3 program studi** beserta contoh skripsi yang mirip. Proyek ini adalah tugas UAS **CPMK0503**, lanjutan dari CPMK0501 (TF-IDF dan BiLSTM) dan CPMK0502 (fine-tuning IndoBERT).

**Penulis:** Muhammad Tibia Nugraha (1237050089)

## Fitur

- Antarmuka chat: siswa menulis minatnya, agen menjawab.
- 3 rekomendasi program studi dengan tingkat keyakinan.
- Contoh skripsi yang paling mirip sebagai penjelasan.
- Agen bertanya lagi jika keyakinan di bawah ambang (maksimal 3 kali).
- Panel **Lihat proses agen** yang menampilkan langkah Observe, Reason, Act, dan Explain.
- Ambang keyakinan dan tombol mulai ulang di sidebar.

## Cara kerja

```
Cerita siswa → Tokenisasi WordPiece → IndoBERT (12 lapis encoder)
→ Probabilitas 49 program studi → 3 rekomendasi + skripsi mirip
```

| Langkah agen | Penjelasan |
|---|---|
| Observe | Menerima dan mengingat cerita siswa |
| Reason | IndoBERT menghitung probabilitas tiap program studi |
| Act | Bertanya lagi bila belum yakin, atau memberi 3 rekomendasi |
| Explain | Menampilkan skripsi yang paling mirip dari data latih |

## Hasil model

Diuji pada 980 abstrak skripsi yang tidak dipakai saat training (49 program studi).

| Model | Akurasi | F1 macro |
|---|---|---|
| TF-IDF + Logistic Regression | 0,681 | 0,674 |
| Embedding + BiLSTM | 0,390 | 0,375 |
| **IndoBERT (fine-tuning)** | **0,700** | **0,694** |

Akurasi **top-3** IndoBERT: **90%**.

## Data dan model

- **Model dasar:** [`indobenchmark/indobert-base-p1`](https://huggingface.co/indobenchmark/indobert-base-p1) (Wilie dkk., 2020, IndoNLU).
- **Data:** [`carlesoctav/skripsi_UI_membership_30K`](https://huggingface.co/datasets/carlesoctav/skripsi_UI_membership_30K), abstrak skripsi UI. Dipakai 49 program studi × 100 abstrak = 4.900 data (latih 3.528, validasi 392, uji 980).

## Struktur proyek

```
agen_jurusan/
├── app.py                  aplikasi Streamlit
├── requirements.txt        daftar library
├── ekspor_dari_colab.py    sel untuk mengekspor model dari notebook
├── .streamlit/config.toml  tema tampilan
└── model/                  tidak ada di repo, harus diisi sendiri
```

## Cara instal

Kebutuhan: Python 3.10 atau lebih baru. GPU tidak wajib untuk menjalankan aplikasi.

**1. Unduh proyek**

```bash
git clone https://github.com/tibianugraha03/agentic-campus-jurusan.git
cd agentic-campus-jurusan
```

**2. Buat environment dan pasang library**

Mac atau Linux:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

Windows (Command Prompt):

```
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
```

**3. Siapkan folder `model/`**

Folder ini **tidak ikut di repo** karena ukurannya besar (sekitar 450 MB) dan berisi cuplikan data yang lisensinya tidak jelas. Dapatkan isinya dengan menjalankan notebook fine-tuning, lalu jalankan `ekspor_dari_colab.py` di sel baru paling bawah. Ekstrak hasilnya ke `model/`:

```
model/
├── indobert_jurusan/   bobot dan tokenizer IndoBERT hasil fine-tuning
├── bank.csv            abstrak untuk pencarian skripsi mirip
├── bank_vek.pt         vektor abstrak (dihitung otomatis jika tidak ada)
└── classes.json        daftar 49 program studi
```

**4. Jalankan**

```bash
python -m streamlit run app.py
```

Buka `http://localhost:8501`. Pemuatan pertama agak lama karena model sedang dimuat.

## Cara memakai

Tulis cerita minat dengan menyebut **topik dan kegiatan** yang disukai, misalnya:

- "Saya tertarik pada pembukuan, laporan keuangan, dan perpajakan."
- "Saya suka ngoding dan penasaran cara membuat aplikasi."

## Keterbatasan

- Model dilatih dengan abstrak skripsi berbahasa formal, jadi hanya mengenali **topik dan kegiatan**. Cerita tentang sifat atau kepribadian (misalnya "suka bertanya seperti wartawan") menghasilkan keyakinan rendah atau jurusan yang kurang tepat.
- Data hanya dari satu universitas dan 49 program studi.
- Teks dipotong pada 256 token.
- Angka keyakinan adalah keluaran softmax dari 49 kelas, bukan jaminan kecocokan.
- Rekomendasi hanya bahan pertimbangan, bukan keputusan akhir.

## Catatan penggunaan

Proyek ini untuk keperluan akademik. Lisensi dataset skripsi UI tidak dinyatakan jelas di halaman Hugging Face-nya, jadi jangan mempublikasikan `model/bank.csv` atau menjalankan aplikasi ini sebagai layanan publik.
