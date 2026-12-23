import cv2
import time
import os
import csv
import numpy as np
from insightface.app import FaceAnalysis

# ---------------- PENGATURAN ----------------
SUMBER = 0                       # 0 = webcam, atau nama file video
KONDISI_OTOMATIS = None          # untuk video: isi nama kondisi, mis. "menoleh"; webcam: biarkan None
PAKET_SCRFD = "buffalo_l"        # coba "buffalo_sc" untuk yang ringan
DET_THRESH = 0.3                 # ambang rendah supaya semua deteksi tercatat
UKURAN_DET = (640, 640)
AMBANG_LAPOR = [0.6, 0.7, 0.8, 0.9]
SKALA_TAMPIL = 1.0
YUNET_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "face_detection_yunet_2023mar.onnx")
KONDISI = {1: "depan_jelas", 2: "menoleh", 3: "jauh",
           4: "tertutup_separuh", 5: "redup_backlight"}
# --------------------------------------------

yunet = cv2.FaceDetectorYN.create(YUNET_FILE, "", (320, 320), DET_THRESH, 0.3, 5000)
scrfd = FaceAnalysis(name=PAKET_SCRFD, allowed_modules=["detection"],
                     providers=["CPUExecutionProvider"])
scrfd.prepare(ctx_id=-1, det_size=UKURAN_DET, det_thresh=DET_THRESH)


def deteksi_yunet(frame):
    h, w = frame.shape[:2]
    yunet.setInputSize((w, h))
    _, wajah = yunet.detect(frame)
    hasil = []
    if wajah is not None:
        for f in wajah:
            x, y, bw, bh = f[:4]
            hasil.append((int(x), int(y), int(x + bw), int(y + bh), float(f[-1])))
    return hasil


def deteksi_scrfd(frame):
    hasil = []
    for f in scrfd.get(frame):
        x1, y1, x2, y2 = f.bbox.astype(int)
        hasil.append((x1, y1, x2, y2, float(f.det_score)))
    return hasil


def gambar(img, daftar, warna):
    for (x1, y1, x2, y2, skor) in daftar:
        cv2.rectangle(img, (x1, y1), (x2, y2), warna, 2)
        cv2.putText(img, f"{skor:.2f}", (x1, max(y1 - 6, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, warna, 2)


# data[kondisi][detektor] = daftar skor terbaik per frame (None = tidak ada wajah)
data = {}


def catat(kondisi, skor_y, skor_s, ms_y, ms_s):
    d = data.setdefault(kondisi, {"YuNet": [], "SCRFD": [], "ms_YuNet": [], "ms_SCRFD": []})
    d["YuNet"].append(skor_y)
    d["SCRFD"].append(skor_s)
    d["ms_YuNet"].append(ms_y)
    d["ms_SCRFD"].append(ms_s)


cap = cv2.VideoCapture(SUMBER, cv2.CAP_DSHOW) if isinstance(SUMBER, int) else cv2.VideoCapture(SUMBER)
if not cap.isOpened():
    print("GAGAL membuka sumber video/kamera.")
    raise SystemExit

kondisi_aktif = KONDISI_OTOMATIS
riwayat_y, riwayat_s = [], []
print("Tombol 1-5 = mulai catat kondisi, 0 = berhenti catat, s = simpan gambar, q = selesai")
for k, v in KONDISI.items():
    print(f"  {k} = {v}")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    t0 = time.perf_counter()
    wy = deteksi_yunet(frame)
    ms_y = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    ws = deteksi_scrfd(frame)
    ms_s = (time.perf_counter() - t0) * 1000

    riwayat_y.append(ms_y); riwayat_y = riwayat_y[-60:]
    riwayat_s.append(ms_s); riwayat_s = riwayat_s[-60:]

    if kondisi_aktif:
        skor_y = max((w_[4] for w_ in wy), default=None)
        skor_s = max((w_[4] for w_ in ws), default=None)
        catat(kondisi_aktif, skor_y, skor_s, ms_y, ms_s)

    kiri, kanan = frame.copy(), frame.copy()
    gambar(kiri, wy, (255, 0, 255))
    gambar(kanan, ws, (0, 200, 255))
    cv2.putText(kiri, f"YuNet | {len(wy)} wajah | {sum(riwayat_y)/len(riwayat_y):.0f} ms",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(kanan, f"SCRFD | {len(ws)} wajah | {sum(riwayat_s)/len(riwayat_s):.0f} ms",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    if kondisi_aktif:
        n = len(data[kondisi_aktif]["YuNet"])
        label, warna = f"REKAM: {kondisi_aktif} ({n} frame)", (0, 0, 255)
    else:
        label, warna = "tidak merekam (tekan 1-5)", (200, 200, 200)
    cv2.putText(kiri, label, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, warna, 2)

    tampil = np.hstack([kiri, kanan])
    if SKALA_TAMPIL != 1.0:
        tampil = cv2.resize(tampil, None, fx=SKALA_TAMPIL, fy=SKALA_TAMPIL)
    cv2.imshow("Banding wajah: YuNet (kiri) vs SCRFD (kanan)", tampil)

    tombol = cv2.waitKey(1) & 0xFF
    if tombol == ord("q"):
        break
    elif tombol == ord("0"):
        kondisi_aktif = None
    elif tombol in [ord(str(i)) for i in KONDISI]:
        kondisi_aktif = KONDISI[int(chr(tombol))]
    elif tombol == ord("s"):
        nama = f"banding_{int(time.time())}.png"
        cv2.imwrite(nama, tampil)
        print("Disimpan:", nama)

cap.release()
cv2.destroyAllWindows()

# ---------------- RINGKASAN ----------------
if not data:
    print("Tidak ada data yang direkam.")
    raise SystemExit

baris_csv = []
judul = ["kondisi", "detektor", "frame", "terdeteksi_%", "skor_rata", "skor_min", "skor_maks"] \
        + [f"skor>={t}_%" for t in AMBANG_LAPOR] + ["ms_rata", "ms_terburuk"]

print("\n=== RINGKASAN PER KONDISI ===")
for kondisi, d in data.items():
    for det in ("YuNet", "SCRFD"):
        skor = d[det]
        ms = d["ms_" + det]
        n = len(skor)
        ada = [s for s in skor if s is not None]
        pct_det = 100 * len(ada) / n
        rata = np.mean(ada) if ada else float("nan")
        mn = min(ada) if ada else float("nan")
        mx = max(ada) if ada else float("nan")
        pct_amb = [100 * sum(1 for s in ada if s >= t) / n for t in AMBANG_LAPOR]
        baris_csv.append([kondisi, det, n, round(pct_det, 1), round(rata, 3), round(mn, 3),
                          round(mx, 3)] + [round(p, 1) for p in pct_amb]
                         + [round(np.mean(ms), 1), round(max(ms), 1)])
        amb_txt = " ".join(f">={t}:{p:.0f}%" for t, p in zip(AMBANG_LAPOR, pct_amb))
        print(f"{kondisi:18s} {det:6s} frame={n:4d} terdeteksi={pct_det:5.1f}% "
              f"skor={rata:.2f} ({mn:.2f}-{mx:.2f}) | {amb_txt} | "
              f"{np.mean(ms):.0f} ms (terburuk {max(ms):.0f})")

with open("hasil_banding.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(judul)
    w.writerows(baris_csv)
print("\nTabel disimpan di hasil_banding.csv (bisa dibuka di Excel).")