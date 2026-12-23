from ultralytics import YOLO
import cv2
import time
import csv
import platform
from collections import defaultdict

# ---------------- PENGATURAN ----------------
MODEL = "yolo26x.pt"
ZONA = (0.25, 0.30, 0.75, 1.00)     # kiri, atas, kanan, bawah (persen layar)
RASIO_TAHAN = 0.60                  # TEBAKAN AWAL: tahan jika luas kotak kedua >= 60% kotak terbesar
ABAIKAN_FRAME_AWAL = 15             # frame pemanasan model tidak dihitung di statistik waktu
SKENARIO = {ord("1"): "satu_orang", ord("2"): "dua_di_belakang",
            ord("3"): "dua_di_samping", ord("4"): "tukar_posisi"}
# --------------------------------------------

try:
    import torch
    GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "tidak ada GPU"
except Exception:
    GPU = "tidak diketahui"
print("Perangkat:", platform.processor() or platform.machine(), "| GPU:", GPU)
print("Tombol: 1=satu_orang 2=dua_di_belakang 3=dua_di_samping 4=tukar_posisi | 0=berhenti merekam | q=selesai")

model = YOLO(MODEL)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("GAGAL membuka kamera. Coba ganti angka 0 menjadi 1.")
    raise SystemExit

label = None          # None = tidak merekam
catatan = []          # (skenario, n_zona, rasio, keputusan, ms)
n_frame = 0
riwayat = []

while True:
    ok, frame = cap.read()
    if not ok:
        break
    h, w = frame.shape[:2]
    zx1, zy1 = int(ZONA[0] * w), int(ZONA[1] * h)
    zx2, zy2 = int(ZONA[2] * w), int(ZONA[3] * h)

    t0 = time.perf_counter()
    hasil = model(frame, classes=[0], conf=0.5, device=0, verbose=False)
    ms = (time.perf_counter() - t0) * 1000
    n_frame += 1
    riwayat = (riwayat + [ms])[-60:]

    kotak = hasil[0].boxes.xyxy.cpu().numpy()
    kandidat = []
    for (x1, y1, x2, y2) in kotak:
        if zx1 <= (x1 + x2) / 2 <= zx2 and zy1 <= y2 <= zy2:
            kandidat.append((x1, y1, x2, y2))
    kandidat.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)

    luas = [(b[2] - b[0]) * (b[3] - b[1]) for b in kandidat]
    rasio = (luas[1] / luas[0]) if len(luas) >= 2 else 0.0
    if not kandidat:
        keputusan = "kosong"
    elif len(kandidat) >= 2 and rasio >= RASIO_TAHAN:
        keputusan = "tahan"
    else:
        keputusan = "buka"

    if label and n_frame > ABAIKAN_FRAME_AWAL:
        catatan.append((label, len(kandidat), round(rasio, 3), keputusan, round(ms, 1)))

    gambar = frame.copy()
    cv2.rectangle(gambar, (zx1, zy1), (zx2, zy2), (255, 200, 0), 2)
    for b in kotak:
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(gambar, (x1, y1), (x2, y2), (150, 150, 150), 1)
    if kandidat and keputusan == "buka":
        x1, y1, x2, y2 = map(int, kandidat[0])
        cv2.rectangle(gambar, (x1, y1), (x2, y2), (0, 200, 0), 3)
        cv2.putText(gambar, "TARGET", (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
    if keputusan == "tahan":
        for b in kandidat[:2]:
            x1, y1, x2, y2 = map(int, b)
            cv2.rectangle(gambar, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(gambar, "TAHAN: satu orang saja", (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    cv2.putText(gambar, f"Orang di zona: {len(kandidat)} | rasio: {rasio:.2f} | {keputusan}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(gambar, f"{sum(riwayat)/len(riwayat):.0f} ms (terburuk {max(riwayat):.0f})",
                (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(gambar, f"Merekam: {label or '-'} ({sum(1 for c in catatan if c[0] == label) if label else 0} frame)",
                (20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("Zona Gerbang", gambar)

    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    elif k in SKENARIO:
        label = SKENARIO[k]
    elif k == ord("0"):
        label = None

cap.release()
cv2.destroyAllWindows()

if not catatan:
    print("Tidak ada data terekam.")
    raise SystemExit

per = defaultdict(list)
for c in catatan:
    per[c[0]].append(c)

print("\n=== RINGKASAN ZONA GERBANG ===")
print(f"Model: {MODEL} | Perangkat: {platform.processor() or platform.machine()} | GPU: {GPU} | rasio tahan: {RASIO_TAHAN}")
for s, rows in per.items():
    n = len(rows)
    tahan = sum(1 for r in rows if r[3] == "tahan")
    n2 = [r[2] for r in rows if r[1] >= 2]
    ms_list = [r[4] for r in rows]
    rs = f"rasio min/rata/maks={min(n2):.2f}/{sum(n2)/len(n2):.2f}/{max(n2):.2f}" if n2 else "rasio: tidak ada frame dengan >=2 orang di zona"
    print(f"{s:16s} frame={n:4d} tahan={100*tahan/n:5.1f}% | {rs} | "
          f"ms rata={sum(ms_list)/n:.0f} terburuk={max(ms_list):.0f}")

nama = f"hasil_zona_{int(time.time())}.csv"
with open(nama, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["skenario", "orang_di_zona", "rasio", "keputusan", "ms"])
    w.writerows(catatan)
print("Tabel disimpan di", nama)