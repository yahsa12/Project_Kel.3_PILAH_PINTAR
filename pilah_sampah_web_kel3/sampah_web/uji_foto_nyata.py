"""
Uji akurasi model dengan FOTO NYATA milikmu (yang tidak ikut training), sekaligus mencari
pengaturan deteksi terbaik (confidence umum + confidence per jenis).

Susun folder foto seperti ini (nama folder = jenis sampah sebenarnya):
    foto_uji/
    ├── organik/     (foto sisa makanan, daun, dst.)
    ├── anorganik/   (botol, kardus, kaleng, dst.)
    ├── residu/      (bungkus snack, styrofoam, masker, dst.)
    └── b3/          (baterai, charger, lampu, dst.)

Jalankan:
    python uji_foto_nyata.py --model best.pt --folder foto_uji --conf 0.35
    python uji_foto_nyata.py --model best.pt --folder foto_uji --mode Maksimal      # pakai preset aplikasi
    python uji_foto_nyata.py --model best.pt --bandingkan                          # bandingkan Cepat/Seimbang/Maksimal

Ukuran yang dilaporkan:
  - Tepat      : kelas dengan confidence TERTINGGI di foto = kelas sebenarnya.
  - Ada benar  : di foto ada minimal satu kotak berkelas sebenarnya (berguna bila foto berisi banyak objek).
  - Sapuan confidence: akurasi untuk beberapa nilai confidence + saran confidence per jenis
    (dihitung dari satu kali deteksi pada confidence rendah, jadi cepat).
Hasil rinci tiap foto disimpan ke hasil_uji_foto.csv.
"""
import argparse
import csv
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from PIL import Image, ImageOps

from detector import KELAS, PRESET, YoloDetector

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CONF_SAPU = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7]


def daftar_foto(root):
    hasil = []
    for asli in KELAS:
        folder = root / asli
        if not folder.exists():
            print(f"[lewati] folder '{asli}' tidak ada")
            continue
        hasil += [(asli, f) for f in sorted(folder.iterdir()) if f.suffix.lower() in EXT]
    return hasil


def deteksi_semua(det, foto, pengaturan):
    """Deteksi tiap foto sekali pada confidence rendah; disaring belakangan untuk tiap ambang."""
    rendah = replace(pengaturan, conf=0.05, conf_kelas={})
    t0, out = time.time(), []
    for asli, f in foto:
        img = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        out.append((asli, f, [(d.kelas, d.conf) for d in det.detect(img, pengaturan=rendah)]))
    return out, (time.time() - t0) / max(len(foto), 1)


def nilai(data, ambang):
    """ambang: fungsi kelas -> confidence minimum. Mengembalikan (tepat, ada, total, matriks, baris)."""
    tepat = ada = 0
    matriks, baris = Counter(), []
    for asli, f, dets in data:
        lolos = [(k, c) for k, c in dets if c >= ambang(k)]
        tebakan = max(lolos, key=lambda x: x[1])[0] if lolos else "tidak terdeteksi"
        punya = any(k == asli for k, _ in lolos)
        tepat += tebakan == asli
        ada += punya
        matriks[(asli, tebakan)] += 1
        baris.append([f.name, asli, tebakan, "ya" if tebakan == asli else "tidak", "ya" if punya else "tidak", len(lolos)])
    return tepat, ada, len(data), matriks, baris


def saran_per_jenis(data):
    """Untuk tiap jenis k: pilih ambang dengan F1 terbaik untuk pertanyaan 'apakah foto ini berisi k?'."""
    saran = {}
    for k in KELAS:
        n_pos = sum(1 for a, _, _ in data if a == k)
        if n_pos == 0:
            continue
        terbaik = None
        for t in CONF_SAPU:
            tp = sum(1 for a, _, d in data if a == k and any(kk == k and c >= t for kk, c in d))
            fp = sum(1 for a, _, d in data if a != k and any(kk == k and c >= t for kk, c in d))
            f1 = 2 * tp / (2 * tp + fp + (n_pos - tp) + 1e-9)
            if terbaik is None or f1 >= terbaik[1] - 1e-9:
                terbaik = (t, f1, tp, fp, n_pos)
        saran[k] = terbaik
    return saran


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--folder", default="foto_uji")
    ap.add_argument("--conf", type=float, default=None, help="confidence untuk laporan rinci (bawaan: dari mode)")
    ap.add_argument("--mode", choices=list(PRESET), default="Seimbang")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--potong", type=int, default=None, help="1 = tidak, 2 = 2x2, 3 = 3x3")
    ap.add_argument("--bandingkan", action="store_true", help="bandingkan semua mode (Cepat/Seimbang/Maksimal)")
    ap.add_argument("--csv", default="hasil_uji_foto.csv")
    args = ap.parse_args()

    root = Path(args.folder)
    if not root.exists():
        raise SystemExit(f"Folder '{root}' tidak ditemukan.")
    foto = daftar_foto(root)
    if not foto:
        raise SystemExit("Tidak ada foto yang ditemukan.")
    det = YoloDetector(args.model)
    asing = det.kelas_tak_dikenal()
    if asing:
        print(f"[peringatan] kelas model belum dipetakan ke 4 jenis: {asing} (tambahkan di peta_kelas.json)")

    if args.bandingkan:
        print(f"{'mode':<10}{'conf':>6}{'tepat':>9}{'ada benar':>11}{'detik/foto':>12}")
        for nama, p in PRESET.items():
            data, dt = deteksi_semua(det, foto, p)
            t, a, n, _, _ = nilai(data, lambda k, c=p.conf: c)
            print(f"{nama:<10}{p.conf:>6.2f}{100 * t / n:>8.1f}%{100 * a / n:>10.1f}%{dt:>12.2f}")
        print("\nPilih mode dengan 'tepat' tertinggi yang kecepatannya masih bisa diterima.")
        return

    p = PRESET[args.mode]
    p = replace(p, imgsz=args.imgsz or p.imgsz, tta=args.tta or p.tta, potong=args.potong or p.potong)
    conf = args.conf if args.conf is not None else p.conf
    print(f"Pengaturan: mode={args.mode} imgsz={p.imgsz} tta={p.tta} potong={p.potong} | {len(foto)} foto")
    data, dt = deteksi_semua(det, foto, p)
    print(f"Rata-rata {dt:.2f} detik per foto")

    tepat, ada, total, matriks, baris = nilai(data, lambda k: conf)
    for b in baris:
        print(f"{'OK ' if b[3] == 'ya' else 'XX '} {b[0]:<30} asli={b[1]:<10} tebak={b[2]}")
    print(f"\n=== Ringkasan (confidence {conf:.2f}) ===")
    print(f"Jumlah foto          : {total}")
    print(f"Tepat (top-1)        : {tepat}/{total} = {100 * tepat / total:.1f}%")
    print(f"Ada kelas yang benar : {ada}/{total} = {100 * ada / total:.1f}%")

    kolom = KELAS + ["tidak terdeteksi"]
    print("\nBaris = jenis sebenarnya, kolom = tebakan model")
    print(f"{'':<12}" + "".join(f"{k[:10]:>12}" for k in kolom))
    for a in KELAS:
        if sum(matriks[(a, k)] for k in kolom) == 0:
            continue
        print(f"{a:<12}" + "".join(f"{matriks[(a, k)]:>12}" for k in kolom))

    print("\n=== Sapuan confidence ===")
    print(f"{'conf':>6}{'tepat':>9}{'ada benar':>11}{'tak terdeteksi':>16}")
    terbaik = None
    for c in CONF_SAPU:
        t, a, n, m, _ = nilai(data, lambda k, c=c: c)
        kosong = sum(v for (x, y), v in m.items() if y == "tidak terdeteksi")
        print(f"{c:>6.2f}{100 * t / n:>8.1f}%{100 * a / n:>10.1f}%{kosong:>16}")
        if terbaik is None or t >= terbaik[1]:   # seri -> pilih conf lebih tinggi (lebih sedikit salah deteksi)
            terbaik = (c, t)
    print(f"-> confidence umum terbaik: {terbaik[0]:.2f}")

    saran = saran_per_jenis(data)
    if saran:
        print("\nSaran confidence per jenis (isi di sidebar > Pengaturan lanjutan > Atur confidence per jenis):")
        for k, (t, f1, tp, fp, npos) in saran.items():
            print(f"  {k:<10} {t:.2f}   (terdeteksi {tp}/{npos} foto {k}, salah muncul di {fp} foto lain, F1={f1:.2f})")
        t, a, n, _, _ = nilai(data, lambda k: saran[k][0] if k in saran else terbaik[0])
        print(f"  Dengan saran ini: tepat {100 * t / n:.1f}%, ada benar {100 * a / n:.1f}%")

    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["foto", "asli", "tebakan_teratas", "tepat", "ada_kelas_benar", "jumlah_kotak"])
        w.writerows(baris)
    print(f"\nRincian per foto: {args.csv}")


if __name__ == "__main__":
    main()
