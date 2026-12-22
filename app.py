"""Agentic Campus: Agen Rekomendasi Jurusan untuk Siswa SMA (CPMK0503 / UAS).

Menjalankan model IndoBERT hasil fine-tuning dari CPMK0502 (UTS).
Jalankan dengan:  streamlit run app.py
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE = Path(__file__).parent
MODEL_DIR = BASE / "model" / "indobert_jurusan"
BANK_CSV = BASE / "model" / "bank.csv"
BANK_VEK = BASE / "model" / "bank_vek.pt"
CLASSES_JSON = BASE / "model" / "classes.json"
MAX_LEN = 256
MAKS_PERTANYAAN = 3

CONTOH_CERITA = [
    "Saya suka ngoding dan penasaran cara membuat aplikasi.",
    "Saya senang mendengarkan curhat teman dan ingin memahami perilaku manusia.",
    "Saya tertarik pada pembukuan, laporan keuangan, dan perpajakan.",
]

st.set_page_config(page_title="Agen Rekomendasi Jurusan", page_icon="🧭", layout="centered")


# ---------------------------------------------------------------- model
def _embed_dengan(tok, model, device, teks, batch=16):
    vek = []
    for i in range(0, len(teks), batch):
        enc = tok(teks[i:i + batch], truncation=True, max_length=MAX_LEN,
                  padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            h = model(**enc, output_hidden_states=True).hidden_states[-1][:, 0]
        vek.append(F.normalize(h, dim=1).cpu())
    return torch.cat(vek)


@st.cache_resource(show_spinner="Memuat model IndoBERT...")
def muat_sumber():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device).eval()
    bank = pd.read_csv(BANK_CSV)

    if CLASSES_JSON.exists():
        classes = json.loads(CLASSES_JSON.read_text(encoding="utf-8"))
    else:
        classes = [model.config.id2label[i] for i in range(model.config.num_labels)]

    if BANK_VEK.exists():
        vek = torch.load(BANK_VEK, map_location="cpu")
    else:  # hitung sekali lalu simpan (lebih lama di CPU)
        vek = _embed_dengan(tok, model, device, bank["teks"].tolist())
        torch.save(vek, BANK_VEK)
    return tok, model, device, bank, vek, classes


def analisis(teks, tok, model, device):
    """Satu kali forward: probabilitas tiap prodi + vektor [CLS] untuk pencarian skripsi mirip."""
    enc = tok(teks, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
    p = out.logits.softmax(-1)[0].cpu()
    q = F.normalize(out.hidden_states[-1][:, 0], dim=1)[0].cpu()
    return p, q


# ---------------------------------------------------------------- agen
def jalankan_agen(cerita, ambang, sumber):
    """Siklus agen: Observe -> Reason -> Act -> Explain. Mengembalikan pesan untuk ditampilkan."""
    tok, model, device, bank, vek, classes = sumber
    ss = st.session_state

    ss.memori.append(cerita.strip())                                   # Observe
    gabungan = " ".join(ss.memori)
    p, q = analisis(gabungan, tok, model, device)                      # Reason
    tertinggi = float(p.max())

    jejak = {
        "observe": f"Cerita ke-{len(ss.memori)} diterima. Teks yang dianalisis: {len(gabungan.split())} kata.",
        "reason": f"Keyakinan tertinggi {tertinggi:.0%} ({classes[int(p.argmax())]}).",
    }

    if tertinggi < ambang and len(ss.memori) < MAKS_PERTANYAAN:        # Act: bertanya lagi
        jejak["act"] = f"Keyakinan {tertinggi:.0%} di bawah ambang {ambang:.0%}, jadi agen bertanya lagi."
        return {"jenis": "tanya", "jejak": jejak,
                "teks": "Ceritamu belum cukup jelas. Pelajaran apa yang kamu suka, "
                        "dan masalah apa yang ingin kamu selesaikan?"}

    jejak["act"] = f"Keyakinan {tertinggi:.0%} dianggap cukup, jadi agen memberi 3 rekomendasi."
    nilai, idx = p.topk(3)
    item = []
    for v, i in zip(nilai.tolist(), idx.tolist()):                     # Explain
        nama = classes[i]
        baris = (bank["prodi"] == nama).to_numpy().nonzero()[0]
        if len(baris):
            terbaik = baris[int((vek[baris] @ q).argmax())]
            contoh = str(bank.loc[terbaik, "teks"]).strip()
        else:
            contoh = ""
        item.append({"prodi": nama, "skor": v, "contoh": contoh})
    jejak["explain"] = "Skripsi paling mirip dicari dari data latih dengan kemiripan vektor [CLS]."
    ss.memori = []
    return {"jenis": "rekomendasi", "jejak": jejak, "item": item}


# ---------------------------------------------------------------- tampilan
def tampilkan(pesan):
    if pesan["jenis"] == "tanya":
        st.write(pesan["teks"])
    else:
        st.write("Ini 3 jurusan yang paling cocok dengan ceritamu.")
        for n, it in enumerate(pesan["item"], 1):
            st.markdown(f"**{n}. {it['prodi']}**")
            st.progress(min(max(it["skor"], 0.0), 1.0), text=f"Keyakinan {it['skor']:.0%}")
            if it["contoh"]:
                with st.expander("Contoh skripsi yang mirip"):
                    st.write(it["contoh"][:400] + ("..." if len(it["contoh"]) > 400 else ""))
    with st.expander("Lihat proses agen"):
        for kunci, label in [("observe", "Observe"), ("reason", "Reason"),
                             ("act", "Act"), ("explain", "Explain")]:
            if kunci in pesan["jejak"]:
                st.markdown(f"**{label}:** {pesan['jejak'][kunci]}")


def mulai_ulang():
    st.session_state.pesan = []
    st.session_state.memori = []


if "pesan" not in st.session_state:
    mulai_ulang()

with st.sidebar:
    st.header("Pengaturan")
    ambang = st.slider(
        "Ambang keyakinan", 0.0, 0.8, 0.30, 0.05,
        help="Jika keyakinan tertinggi di bawah angka ini, agen meminta cerita tambahan "
             f"(maksimal {MAKS_PERTANYAAN} kali).")
    st.button("Mulai ulang percakapan", on_click=mulai_ulang, use_container_width=True)
    st.divider()
    st.subheader("Cara agen bekerja")
    st.markdown(
        "1. **Observe:** menerima dan mengingat cerita siswa.\n"
        "2. **Reason:** IndoBERT menghitung probabilitas tiap program studi.\n"
        "3. **Act:** bertanya lagi bila belum yakin, atau memberi 3 rekomendasi.\n"
        "4. **Explain:** menampilkan skripsi yang paling mirip.")
    st.divider()
    st.caption(
        "Model: indobenchmark/indobert-base-p1 (fine-tuning). "
        "Data: abstrak skripsi UI dari Hugging Face (carlesoctav/skripsi_UI_membership_30K).")

st.title("Agen Rekomendasi Jurusan")
st.write("Ceritakan minat dan kegiatan yang kamu sukai. Agen akan menyarankan program studi yang topiknya paling dekat.")

if not (MODEL_DIR.exists() and BANK_CSV.exists()):
    st.error("File model belum ditemukan. Salin folder hasil ekspor dari Colab ke folder `model/` "
             "(berisi `indobert_jurusan/`, `bank.csv`, dan `classes.json`), lalu muat ulang halaman.")
    st.stop()

sumber = muat_sumber()

if not st.session_state.pesan:
    st.write("Atau coba salah satu contoh:")
    for k, c in enumerate(CONTOH_CERITA):
        if st.button(c, key=f"contoh{k}", use_container_width=True):
            st.session_state.tertunda = c
            st.rerun()

for pesan in st.session_state.pesan:
    with st.chat_message(pesan["peran"]):
        if pesan["peran"] == "user":
            st.write(pesan["teks"])
        else:
            tampilkan(pesan)

cerita = st.chat_input("Tulis ceritamu di sini...") or st.session_state.pop("tertunda", None)
if cerita:
    st.session_state.pesan.append({"peran": "user", "teks": cerita})
    with st.chat_message("user"):
        st.write(cerita)
    with st.chat_message("assistant"):
        with st.spinner("Agen sedang menganalisis..."):
            balasan = jalankan_agen(cerita, ambang, sumber)
        tampilkan(balasan)
    balasan["peran"] = "assistant"
    st.session_state.pesan.append(balasan)

st.caption("Rekomendasi berasal dari model dan abstrak skripsi UI. Gunakan sebagai bahan pertimbangan, bukan keputusan akhir.")
