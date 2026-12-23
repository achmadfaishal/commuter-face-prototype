import cv2
import time
import os
import csv
import numpy as np
from collections import defaultdict
from insightface.app import FaceAnalysis

# ---------------- PENGATURAN ----------------
SUMBER = 0
PAKET = "buffalo_l"
NAMA_TARGET = "saya"             # nama untuk wajah yang didaftarkan
DET_THRESH = 0.5
UKURAN_DET = (640, 640)
MIN_LEBAR_DAFTAR = 80            # px; wajah minimal saat mendaftar
MIN_SKOR_DAFTAR = 0.6            # skor deteksi minimal saat mendaftar
AMBANG_TAMPIL = 0.4              # hanya untuk warna di layar, BUKAN keputusan akhir
AMBANG_SWEEP = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
KONDISI = {1: "depan_jelas", 2: "menoleh", 3: "jauh",
           4: "tertutup_separuh", 5: "redup_backlight"}
PERAN = ["asli", "orang_lain", "foto_layar"]
FILE_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "database_wajah.npz")
# --------------------------------------------

app = FaceAnalysis(name=PAKET, allowed_modules=["detection", "recognition"],
                   providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=UKURAN_DET, det_thresh=DET_THRESH)


def muat_db():
    if os.path.exists(FILE_DB):
        z = np.load(FILE_DB, allow_pickle=False)
        return {k: z[k] for k in z.files}
    return {}


def simpan_db(db):
    np.savez(FILE_DB, **db)


def cocokkan(emb):
    """Kembalikan (nama, skor) dari sampel yang paling mirip. Cosine similarity."""
    nama_terbaik, skor_terbaik = None, -1.0
    for nama, sampel in db.items():
        skor = float(np.max(sampel @ emb))
        if skor > skor_terbaik:
            nama_terbaik, skor_terbaik = nama, skor
    return nama_terbaik, skor_terbaik


def tampilkan_ringkasan(catatan):
    if not catatan:
        print("Tidak ada data yang direkam.")
        return
    grup = defaultdict(list)
    for peran, kond, skor in catatan:
        grup[(peran, kond)].append(skor)
    urut = sorted(grup.items(), key=lambda kv: (PERAN.index(kv[0][0]), kv[0][1]))

    baris_csv = []
    print("\n=== SKOR KEMIRIPAN PER PERAN & KONDISI ===")
    for (peran, kond), daftar in urut:
        n = len(daftar)
        ada = [s for s in daftar if s is not None]
        pct_det = 100 * len(ada) / n
        rata = np.mean(ada) if ada else float("nan")
        mn = min(ada) if ada else float("nan")
        mx = max(ada) if ada else float("nan")
        print(f"{peran:11s} {kond:17s} frame={n:4d} terdeteksi={pct_det:5.1f}% "
              f"skor rata={rata:.2f} (min {mn:.2f}, maks {mx:.2f})")

    print("\n=== KESALAHAN PER AMBANG ===")
    print("asli: % frame DITOLAK (termasuk wajah tak terdeteksi)")
    print("lainnya: % frame DITERIMA (seharusnya 0)")
    print(f"{'peran':11s} {'kondisi':17s} " + " ".join(f"{t:>5.2f}" for t in AMBANG_SWEEP))
    for (peran, kond), daftar in urut:
        n = len(daftar)
        nilai = []
        for t in AMBANG_SWEEP:
            diterima = sum(1 for s in daftar if s is not None and s >= t)
            nilai.append(100 * (n - diterima) / n if peran == "asli" else 100 * diterima / n)
        print(f"{peran:11s} {kond:17s} " + " ".join(f"{v:5.1f}" for v in nilai))

        ada = [s for s in daftar if s is not None]
        baris_csv.append([peran, kond, "salah_tolak_%" if peran == "asli" else "salah_terima_%",
                          n, round(100 * len(ada) / n, 1),
                          round(float(np.mean(ada)), 3) if ada else "",
                          round(float(min(ada)), 3) if ada else "",
                          round(float(max(ada)), 3) if ada else ""]
                         + [round(v, 1) for v in nilai])

    with open("hasil_arcface.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["peran", "kondisi", "jenis", "frame", "terdeteksi_%",
                    "skor_rata", "skor_min", "skor_maks"] + [f"ambang_{t}" for t in AMBANG_SWEEP])
        w.writerows(baris_csv)
    print("\nTabel disimpan di hasil_arcface.csv")


db = muat_db()

cap = cv2.VideoCapture(SUMBER, cv2.CAP_DSHOW) if isinstance(SUMBER, int) else cv2.VideoCapture(SUMBER)
if not cap.isOpened():
    print("GAGAL membuka kamera.")
    raise SystemExit

idx_peran = 0
kondisi_aktif = None
catatan = []          # (peran, kondisi, skor atau None)
riwayat_ms = []

print("d = daftar sampel | 1-5 = rekam kondisi | 0 = stop rekam | p = ganti peran | q = selesai")
for k, v in KONDISI.items():
    print(f"  {k} = {v}")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    t0 = time.perf_counter()
    faces = app.get(frame)
    wajah, nama, skor = None, None, None
    if faces:
        wajah = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        if db:
            nama, skor = cocokkan(wajah.normed_embedding)
    ms = (time.perf_counter() - t0) * 1000
    riwayat_ms.append(ms)
    riwayat_ms = riwayat_ms[-60:]

    peran = PERAN[idx_peran]
    if kondisi_aktif and db:
        catatan.append((peran, kondisi_aktif, skor))

    tampil = frame.copy()
    for f in faces:
        x1, y1, x2, y2 = f.bbox.astype(int)
        cv2.rectangle(tampil, (x1, y1), (x2, y2), (150, 150, 150), 1)
    if wajah is not None:
        x1, y1, x2, y2 = wajah.bbox.astype(int)
        if skor is None:
            warna, teks = (0, 165, 255), "belum ada pendaftaran"
        else:
            warna = (0, 200, 0) if skor >= AMBANG_TAMPIL else (0, 0, 255)
            teks = f"{nama} {skor:.2f}"
        cv2.rectangle(tampil, (x1, y1), (x2, y2), warna, 3)
        cv2.putText(tampil, teks, (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, warna, 2)

    n_sampel = len(db.get(NAMA_TARGET, []))
    rekam = f"REKAM: {kondisi_aktif}" if kondisi_aktif else "tidak merekam"
    cv2.putText(tampil, f"Peran: {peran} | {rekam}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(tampil, f"Sampel terdaftar: {n_sampel} | {sum(riwayat_ms)/len(riwayat_ms):.0f} ms",
                (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow("Uji ArcFace", tampil)

    tombol = cv2.waitKey(1) & 0xFF
    if tombol == ord("q"):
        break
    elif tombol == ord("0"):
        kondisi_aktif = None
    elif tombol in [ord(str(i)) for i in KONDISI]:
        kondisi_aktif = KONDISI[int(chr(tombol))]
    elif tombol == ord("p"):
        idx_peran = (idx_peran + 1) % len(PERAN)
        kondisi_aktif = None
        print("Peran sekarang:", PERAN[idx_peran])
    elif tombol == ord("d"):
        if wajah is None:
            print("Tidak ada wajah.")
        elif len(faces) > 1:
            print("Harus tepat satu wajah saat mendaftar.")
        elif (wajah.bbox[2] - wajah.bbox[0]) < MIN_LEBAR_DAFTAR or wajah.det_score < MIN_SKOR_DAFTAR:
            print("Wajah terlalu kecil atau kurang jelas. Dekatkan dan hadap kamera.")
        else:
            e = wajah.normed_embedding.astype(np.float32)
            db[NAMA_TARGET] = np.vstack([db[NAMA_TARGET], e]) if NAMA_TARGET in db else e[None, :]
            simpan_db(db)
            print(f"Sampel ke-{len(db[NAMA_TARGET])} untuk '{NAMA_TARGET}' tersimpan.")

cap.release()
cv2.destroyAllWindows()
tampilkan_ringkasan(catatan)