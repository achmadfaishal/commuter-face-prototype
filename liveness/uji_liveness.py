import cv2
import time
import os
import csv
import random
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from collections import defaultdict

# ---------------- PENGATURAN ----------------
SUMBER = 0
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")
POOL = ["kedip", "toleh_kiri", "toleh_kanan"]
JUMLAH_TANTANGAN = 2
BATAS_WAKTU = 5.0          # detik per tantangan
DURASI_KALIBRASI = 1.0     # detik menghadap lurus sebelum mulai
JEDA_ANTAR = 1.0           # detik kembali menghadap kamera di antara tantangan
KEDIP_TUTUP = 0.5          # skor kedip (kedua mata) di atas ini = mata tertutup
KEDIP_BUKA = 0.25          # di bawah ini = mata terbuka
TOLEH_DELTA = 0.12         # pergeseran rasio hidung dari posisi lurus
TOLEH_TAHAN = 3            # frame berturut-turut yang harus memenuhi
WAJAH_HILANG_MAKS = 0.7    # detik
TANDA_ARAH = 1             # ganti ke -1 kalau kiri/kanan terbalik
PERAN = ["asli", "foto_layar_diam", "foto_layar_gerak", "video_ulang"]
LABEL = {"kedip": "KEDIPKAN MATA",
         "toleh_kiri": "TOLEH KE KIRI (kiri Anda)",
         "toleh_kanan": "TOLEH KE KANAN (kanan Anda)"}
# --------------------------------------------

if not os.path.exists(MODEL):
    print("File face_landmarker.task tidak ditemukan di folder skrip ini. Unduh dulu.")
    raise SystemExit

opsi = vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    output_face_blendshapes=True,
)
landmarker = vision.FaceLandmarker.create_from_options(opsi)


def ukur(hasil):
    """Kembalikan (skor_kedip, rasio_hidung) atau None kalau tidak ada wajah."""
    if not hasil.face_landmarks:
        return None
    lm = hasil.face_landmarks[0]
    skor = {}
    if hasil.face_blendshapes:
        skor = {c.category_name: c.score for c in hasil.face_blendshapes[0]}
    kedip = min(skor.get("eyeBlinkLeft", 0.0), skor.get("eyeBlinkRight", 0.0))
    lebar = lm[454].x - lm[234].x
    if abs(lebar) < 1e-6:
        return None
    rasio = (lm[1].x - lm[234].x) / lebar     # ~0.5 = lurus; naik = toleh ke kiri Anda
    return kedip, rasio


cap = cv2.VideoCapture(SUMBER, cv2.CAP_DSHOW) if isinstance(SUMBER, int) else cv2.VideoCapture(SUMBER)
if not cap.isOpened():
    print("GAGAL membuka kamera.")
    raise SystemExit

idx_peran = 0
fase = "idle"            # idle, kalibrasi, tantangan, jeda, hasil
daftar = []
idx_t = 0
t_fase = 0.0
t_percobaan = 0.0
kal_sampel = []
baseline = 0.5
hilang_sejak = None
sudah_buka = False
tertutup = False
hitung_toleh = 0
pesan = ""
catatan = []             # (peran, hasil, alasan, detik, tantangan)
t0 = time.perf_counter()
last_ts = -1


def akhiri(lulus, alasan):
    global fase, pesan
    detik = time.perf_counter() - t_percobaan
    catatan.append((PERAN[idx_peran], "lulus" if lulus else "gagal", alasan,
                    round(detik, 2), "+".join(daftar)))
    pesan = "LULUS" if lulus else f"GAGAL: {alasan}"
    fase = "hasil"


print("SPASI = mulai percobaan | p = ganti peran | q = selesai")

while True:
    ok, frame = cap.read()
    if not ok:
        break
    sekarang = time.perf_counter()
    ts = int((sekarang - t0) * 1000)
    if ts <= last_ts:
        ts = last_ts + 1
    last_ts = ts

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    hasil = landmarker.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
    ukuran = ukur(hasil)
    ada = ukuran is not None
    kedip, rasio = ukuran if ada else (0.0, 0.5)

    # wajah hilang terlalu lama = gagal
    if fase in ("kalibrasi", "tantangan", "jeda"):
        if ada:
            hilang_sejak = None
        elif hilang_sejak is None:
            hilang_sejak = sekarang
        elif sekarang - hilang_sejak > WAJAH_HILANG_MAKS:
            akhiri(False, "wajah_hilang")

    if fase == "kalibrasi":
        if ada:
            kal_sampel.append(rasio)
        if sekarang - t_fase >= DURASI_KALIBRASI:
            if len(kal_sampel) < 5:
                akhiri(False, "wajah_tidak_stabil")
            else:
                baseline = float(np.median(kal_sampel))
                fase = "tantangan"
                t_fase = sekarang
                sudah_buka, tertutup, hitung_toleh = False, False, 0

    elif fase == "tantangan":
        jenis = daftar[idx_t]
        berhasil = False
        if ada:
            if jenis == "kedip":
                if kedip < KEDIP_BUKA:
                    if tertutup:
                        berhasil = True      # mata tertutup lalu terbuka lagi
                    sudah_buka = True
                elif kedip > KEDIP_TUTUP and sudah_buka:
                    tertutup = True
            else:
                d = TANDA_ARAH * (rasio - baseline)
                if jenis == "toleh_kanan":
                    d = -d
                hitung_toleh = hitung_toleh + 1 if d >= TOLEH_DELTA else 0
                if hitung_toleh >= TOLEH_TAHAN:
                    berhasil = True
        if berhasil:
            idx_t += 1
            if idx_t >= len(daftar):
                akhiri(True, "-")
            else:
                fase = "jeda"
                t_fase = sekarang
        elif sekarang - t_fase > BATAS_WAKTU:
            akhiri(False, "waktu_habis_" + jenis)

    elif fase == "jeda":
        if sekarang - t_fase >= JEDA_ANTAR:
            fase = "tantangan"
            t_fase = sekarang
            sudah_buka, tertutup, hitung_toleh = False, False, 0

    # ---------- tampilan ----------
    tampil = frame.copy()
    H, W = tampil.shape[:2]
    peran = PERAN[idx_peran]
    n_peran = [c for c in catatan if c[0] == peran]
    n_lulus = sum(1 for c in n_peran if c[1] == "lulus")
    cv2.putText(tampil, f"Peran: {peran} | percobaan: {len(n_peran)} | lulus: {n_lulus}",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(tampil, f"wajah: {'ada' if ada else 'TIDAK ADA'} | kedip {kedip:.2f} | "
                        f"rasio {rasio:.2f} | base {baseline:.2f}",
                (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    if fase == "idle":
        teks, warna = "SPASI = mulai | p = ganti peran | q = selesai", (255, 255, 255)
    elif fase == "kalibrasi":
        teks, warna = "Hadap lurus ke kamera...", (0, 255, 255)
    elif fase == "tantangan":
        sisa = max(0.0, BATAS_WAKTU - (sekarang - t_fase))
        teks = f"{idx_t + 1}/{len(daftar)}: {LABEL[daftar[idx_t]]}  ({sisa:.1f} s)"
        warna = (0, 165, 255)
    elif fase == "jeda":
        teks, warna = "Bagus. Kembali hadap kamera...", (0, 200, 0)
    else:
        teks = pesan + "  (SPASI = ulang)"
        warna = (0, 200, 0) if pesan == "LULUS" else (0, 0, 255)
    cv2.putText(tampil, teks, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, warna, 2)

    cv2.imshow("Uji Liveness", tampil)
    tombol = cv2.waitKey(1) & 0xFF
    if tombol == ord("q"):
        break
    elif tombol == ord("p") and fase in ("idle", "hasil"):
        idx_peran = (idx_peran + 1) % len(PERAN)
    elif tombol == 32 and fase in ("idle", "hasil"):
        daftar = random.sample(POOL, JUMLAH_TANTANGAN)
        idx_t = 0
        kal_sampel = []
        hilang_sejak = None
        fase = "kalibrasi"
        t_fase = sekarang
        t_percobaan = sekarang

cap.release()
cv2.destroyAllWindows()
landmarker.close()

# ---------------- RINGKASAN ----------------
if not catatan:
    print("Tidak ada percobaan.")
    raise SystemExit

per = defaultdict(list)
for c in catatan:
    per[c[0]].append(c)

print("\n=== RINGKASAN LIVENESS ===")
for p in PERAN:
    daftar_c = per.get(p)
    if not daftar_c:
        continue
    n = len(daftar_c)
    lulus_c = [c for c in daftar_c if c[1] == "lulus"]
    alasan = defaultdict(int)
    for c in daftar_c:
        if c[1] == "gagal":
            alasan[c[2]] += 1
    rata = np.mean([c[3] for c in lulus_c]) if lulus_c else float("nan")
    print(f"{p:17s} percobaan={n:3d} lulus={len(lulus_c):3d} ({100 * len(lulus_c) / n:.0f}%) "
          f"waktu rata-rata lulus={rata:.1f}s | gagal: {dict(alasan)}")

nama = f"hasil_liveness_{int(time.time())}.csv"
with open(nama, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["peran", "hasil", "alasan", "detik", "tantangan"])
    w.writerows(catatan)
print("Tabel disimpan di", nama)