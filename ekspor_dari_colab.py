# Tempel di sel kode BARU, paling bawah notebook UTS (setelah sel 16), lalu jalankan.
# Harus dijalankan di sesi yang masih menyimpan variabel model, classes, bank, dan bank_vek.
import os, json, shutil
from google.colab import files

TUJUAN = "agen_jurusan_model"
os.makedirs(TUJUAN, exist_ok=True)

model.save_pretrained(f"{TUJUAN}/indobert_jurusan")
tokenizer.save_pretrained(f"{TUJUAN}/indobert_jurusan")
bank[["teks", "prodi"]].to_csv(f"{TUJUAN}/bank.csv", index=False)
torch.save(bank_vek, f"{TUJUAN}/bank_vek.pt")
with open(f"{TUJUAN}/classes.json", "w", encoding="utf-8") as f:
    json.dump(classes, f, ensure_ascii=False)

shutil.make_archive(TUJUAN, "zip", TUJUAN)
print("Ukuran zip (MB):", round(os.path.getsize(f"{TUJUAN}.zip") / 1e6))
files.download(f"{TUJUAN}.zip")
