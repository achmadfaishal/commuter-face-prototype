import cv2
import csv
import time
import numpy as np
from collections import defaultdict
from pathlib import Path

try:
    from src.inference import load_model, infer, process_with_logits, crop
    from src.detection import load_detector, detect
except ImportError as e:
    print("Gagal mengimpor kode repo:", e)
    print("Pastikan file ini ada di folder face-antispoof-onnx (sejajar demo.py) dan dijalankan dari sana.")
    raise SystemExit

# ---------------- PENGATURAN ----------------
SUMBER = 0
BASE = Path(__file__).parent
DETECTOR_FILE = BASE / "models" / "detector_quantized.onnx"
LIVENESS_FILE = BASE / "models" / "best_model_quantized.onnx"
UKURAN_MODEL = 128                 # sesuai model
EXPANSION = 1.5                    # sama dengan nilai bawaan demo.py
MARGIN = 5
PROB_AMBANG = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]   # minimal probabilitas "real"
KONDISI = {1: "depan_jelas", 2: "menoleh", 3: "jauh",
           4: "tertutup_separuh", 5: "redup_backlight"}
PERAN = ["asli", "foto_layar", "video_ulang", "foto_cetak"]
# --------------------------------------------

for f in (DETECTOR_FILE, LIVENESS_FILE):
    if not f.exists():
        print("File model tidak ditemukan:", f)
        raise SystemExit

detektor = load_detector(str(DETECTOR_FILE), (320, 320))
sesi, nama_input = load_model(str(LIVENESS_FILE))
if detektor is None or sesi is None:
    print("Gagal memuat model.")
    raise SystemExit

logit_ambang = {p: float(np.log(p / (1 - p))) for p in PROB_AMBANG}

cap = cv2.VideoCapture(SUMBER, cv2.CAP_DSHOW) if isinstance(SUMBER, int) else cv2.VideoCapture(SUMBER)
if not cap.isOpened():
    print("GAGAL membuka kamera.")
    raise SystemExit
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

idx_peran = 0
kondisi_aktif = None
catatan = defaultdict(list)   # (peran, kondisi) -> per frame: None atau (logit_diff, {ambang: is_real})
semua_ms = []
riwayat_ms = []

print("1-5 = rekam kondisi | 0 = stop | p = ganti peran | q = selesai")
for k, v in KONDISI.items():
    print(f"  {k} = {v}")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    t0 = time.perf_counter()
    kotak, utama, hasil = None, None, None
    faces = detect(rgb, detektor, margin=MARGIN)
    if faces:
        f = max(faces, key=lambda z: z["bbox"]["width"] * z["bbox"]["height"])
        b = f["bbox"]
        x, y, w, h = int(b["x"]), int(b["y"]), int(b["width"]), int(b["height"])
        try:
            potongan = crop(rgb, (x, y, x + w, y + h), EXPANSION)
            pred = infer([potongan], sesi, nama_input, UKURAN_MODEL)[0]
            utama = process_with_logits(pred, logit_ambang[0.5])
            flags = {p: bool(process_with_logits(pred, logit_ambang[p])["is_real"])
                     for p in PROB_AMBANG}
            hasil = (float(utama["logit_diff"]), flags)
            kotak = (x, y, w, h)
        except Exception as e:
            print("Peringatan:", e)
    ms = (time.perf_counter() - t0) * 1000
    semua_ms.append(ms)
    riwayat_ms = (riwayat_ms + [ms])[-60:]

    peran = PERAN[idx_peran]
    if kondisi_aktif:
        catatan[(peran, kondisi_aktif)].append(hasil)

    tampil = frame.copy()
    if kotak is not None and utama is not None:
        x, y, w, h = kotak
        warna = (0, 200, 0) if utama["is_real"] else (0, 0, 255)
        cv2.rectangle(tampil, (x, y), (x + w, y + h), warna, 2)
        cv2.putText(tampil, f"{str(utama['status']).upper()}: {utama['logit_diff']:.2f}",
                    (x, max(y - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, warna, 2)
    rekam = f"REKAM: {kondisi_aktif} ({len(catatan[(peran, kondisi_aktif)])})" if kondisi_aktif else "tidak merekam"
    cv2.putText(tampil, f"Peran: {peran} | {rekam}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(tampil, f"{sum(riwayat_ms) / len(riwayat_ms):.0f} ms", (10, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow("Uji Anti-Spoofing Pasif", tampil)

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

cap.release()
cv2.destroyAllWindows()

# ---------------- RINGKASAN ----------------
if not catatan:
    print("Tidak ada data yang direkam.")
    raise SystemExit

urut = sorted(catatan.items(), key=lambda kv: (PERAN.index(kv[0][0]), kv[0][1]))
ms_stabil = semua_ms[10:] if len(semua_ms) > 10 else semua_ms

print("\n=== SKOR PER PERAN & KONDISI (logit_diff makin tinggi = makin 'real') ===")
for (peran, kond), data in urut:
    n = len(data)
    ada = [d for d in data if d is not None]
    ld = [d[0] for d in ada]
    print(f"{peran:11s} {kond:17s} frame={n:4d} terdeteksi={100 * len(ada) / n:5.1f}% "
          f"logit rata={np.mean(ld) if ld else float('nan'):.2f} "
          f"(min {min(ld) if ld else float('nan'):.2f}, maks {max(ld) if ld else float('nan'):.2f})")

print("\n=== PERSEN FRAME PER AMBANG (ambang = minimal probabilitas 'real') ===")
print("asli: % frame DITOLAK (dianggap spoof atau wajah tak terdeteksi)")
print("lainnya: % frame LOLOS (dianggap real; serangan berhasil, seharusnya 0)")
print(f"{'peran':11s} {'kondisi':17s} " + " ".join(f"{p:>5.2f}" for p in PROB_AMBANG))
baris_csv = []
for (peran, kond), data in urut:
    n = len(data)
    ada = [d for d in data if d is not None]
    nilai = []
    for p in PROB_AMBANG:
        dianggap_real = sum(1 for d in ada if d[1][p])
        nilai.append(100 * (n - dianggap_real) / n if peran == "asli" else 100 * dianggap_real / n)
    print(f"{peran:11s} {kond:17s} " + " ".join(f"{v:5.1f}" for v in nilai))
    ld = [d[0] for d in ada]
    baris_csv.append([peran, kond, "salah_tolak_%" if peran == "asli" else "lolos_%", n,
                      round(100 * len(ada) / n, 1),
                      round(float(np.mean(ld)), 3) if ld else "",
                      round(float(min(ld)), 3) if ld else "",
                      round(float(max(ld)), 3) if ld else ""] + [round(v, 1) for v in nilai])

print(f"\nWaktu deteksi+anti-spoof: rata-rata {np.mean(ms_stabil):.1f} ms, terburuk {max(ms_stabil):.1f} ms")

nama_csv = f"hasil_antispoof_{int(time.time())}.csv"
with open(nama_csv, "w", newline="", encoding="utf-8") as fcsv:
    w = csv.writer(fcsv)
    w.writerow(["peran", "kondisi", "jenis", "frame", "terdeteksi_%",
                "logit_rata", "logit_min", "logit_maks"] + [f"ambang_{p}" for p in PROB_AMBANG])
    w.writerows(baris_csv)
print("Tabel disimpan di", nama_csv)