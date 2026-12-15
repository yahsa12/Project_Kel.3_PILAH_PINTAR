"""Inferensi YOLO, pemetaan kelas ke jenis sampah, dan visualisasi kotak deteksi.

Inferensi mendukung ukuran input yang dapat diatur, TTA, tiling, auto-kontras,
ambang confidence per jenis, dan penggabungan kotak lintas jenis.
"""
import json
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont, ImageOps

KELAS = ["organik", "anorganik", "residu", "b3"]
LABEL = {"organik": "Organik", "anorganik": "Anorganik", "residu": "Residu", "b3": "B3"}
WARNA = {"organik": "#2e9e5b", "anorganik": "#e0a800", "residu": "#7f8c8d", "b3": "#d64541"}

# ------------------------------------------------------------------ pemetaan kelas model ke jenis sampah
# Nama kelas umum pada dataset publik dipetakan ke 4 jenis; dapat ditambah melalui peta_kelas.json.
PETA_BAWAAN = {
    "organik": ["organik", "organic", "biological", "biodegradable", "food", "food_waste", "sisa_makanan",
                "makanan", "daun", "leaf", "leaves", "fruit", "buah", "vegetable", "sayur", "kulit_buah"],
    "anorganik": ["anorganik", "inorganic", "recyclable", "plastic", "plastik", "plastic_bottle", "botol_plastik",
                  "bottle", "botol", "pet", "paper", "kertas", "cardboard", "kardus", "metal", "logam", "besi",
                  "can", "kaleng", "aluminium", "aluminum", "glass", "kaca", "botol_kaca"],
    "residu": ["residu", "residue", "trash", "other", "lainnya", "styrofoam", "sachet", "saset", "bungkus",
               "snack_wrapper", "wrapper", "mask", "masker", "tissue", "tisu", "diaper", "popok",
               "cigarette", "puntung", "rokok"],
    "b3": ["b3", "hazardous", "battery", "baterai", "e_waste", "ewaste", "electronic", "elektronik",
           "lamp", "lampu", "bulb", "medicine", "obat", "syringe", "suntik", "aerosol", "charger"],
}
# Nama kelas rinci -> bahan anorganik (sesuai nilai_guna.DEFAULT).
BAHAN = {
    "plastic_bottle": "Botol plastik PET (bersih)", "botol_plastik": "Botol plastik PET (bersih)",
    "pet": "Botol plastik PET (bersih)", "bottle": "Botol plastik PET (bersih)", "botol": "Botol plastik PET (bersih)",
    "plastic": "Plastik campur / gabrukan", "plastik": "Plastik campur / gabrukan",
    "paper": "Kertas (koran/HVS)", "kertas": "Kertas (koran/HVS)",
    "cardboard": "Kardus", "kardus": "Kardus",
    "can": "Kaleng aluminium", "kaleng": "Kaleng aluminium", "aluminium": "Kaleng aluminium", "aluminum": "Kaleng aluminium",
    "metal": "Besi", "logam": "Besi", "besi": "Besi",
    "glass": "Botol kaca", "kaca": "Botol kaca", "botol_kaca": "Botol kaca",
}
PETA_PATH = Path(__file__).parent / "peta_kelas.json"


def normal(nama):
    return str(nama).strip().lower().replace(" ", "_").replace("-", "_")


def muat_peta(path=PETA_PATH):
    peta = {normal(n): jenis for jenis, daftar in PETA_BAWAAN.items() for n in daftar}
    path = Path(path)
    if path.exists():
        try:
            peta.update({normal(k): normal(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()})
        except Exception:
            pass
    return peta


# ------------------------------------------------------------------ pengaturan deteksi
@dataclass
class Pengaturan:
    conf: float = 0.35            # ambang umum
    imgsz: int = 640              # ukuran input model; 960/1280 membantu objek kecil (lebih lambat)
    tta: bool = False             # test-time augmentation (lebih lambat ~2-3x)
    potong: int = 1               # 1 = tidak dipotong, 2 = 2x2, 3 = 3x3 (+ gambar utuh)
    tumpang: float = 0.2          # tumpang tindih antar potongan
    gabung_iou: float = 0.5       # IoU untuk menggabung kotak ganda
    lintas_jenis: bool = True     # satu benda = satu label (ambil confidence tertinggi)
    perbaiki_cahaya: bool = False
    conf_kelas: dict = field(default_factory=dict)   # {"b3": 0.25, ...}; kosong = pakai `conf`

    def ambang(self, kelas):
        return float(self.conf_kelas.get(kelas, self.conf))

    def conf_min(self):
        return min([self.conf] + [float(v) for v in self.conf_kelas.values()])


# Preset untuk sidebar aplikasi. Webcam live hanya memakai conf + imgsz (TTA/potong terlalu lambat untuk video).
PRESET = {
    "Cepat": Pengaturan(conf=0.4, imgsz=640),
    "Seimbang": Pengaturan(conf=0.35, imgsz=960),
    "Maksimal": Pengaturan(conf=0.25, imgsz=1280, tta=True, potong=2, perbaiki_cahaya=True),
}


@dataclass
class Deteksi:
    kelas: str                 # jenis: organik / anorganik / residu / b3 (atau nama asli bila tak dikenal)
    conf: float
    box: tuple                 # x1, y1, x2, y2 (piksel)
    id: Optional[int] = None   # id pelacakan (mode webcam live)
    nama: str = ""             # nama kelas asli dari model (misal "plastic_bottle")

    @property
    def bahan(self):
        return BAHAN.get(normal(self.nama))


# ------------------------------------------------------------------ penggabung kotak (NMS sederhana)
def _iou(a, b):
    """Mengembalikan (IoU, bagian kotak terkecil yang tertutup kotak lain)."""
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    la = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    lb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (la + lb - inter + 1e-9), inter / (min(la, lb) + 1e-9)


def gabung(deteksi, iou=0.5, lintas_jenis=True, isi=0.85):
    """Buang kotak ganda. Kotak kalah bila IoU >= iou dengan kotak yang lebih yakin, atau bila hampir
    seluruhnya (>= isi) tertutup kotak tsb (pecahan objek di tepi potongan gambar)."""
    tetap = []
    for d in sorted(deteksi, key=lambda d: d.conf, reverse=True):
        ganda = False
        for t in tetap:
            if not lintas_jenis and t.kelas != d.kelas:
                continue
            u, frac = _iou(d.box, t.box)
            if u >= iou or frac >= isi:
                ganda = True
                break
        if not ganda:
            tetap.append(d)
    return tetap


def potongan(w, h, n, tumpang=0.2):
    """Kotak-kotak potongan n x n yang saling tumpang tindih (kosong bila n <= 1)."""
    if n <= 1:
        return []
    tw, th = w / (n - (n - 1) * tumpang), h / (n - (n - 1) * tumpang)
    sx, sy = tw * (1 - tumpang), th * (1 - tumpang)
    return [(int(i * sx), int(j * sy), int(min(w, i * sx + tw)), int(min(h, j * sy + th)))
            for j in range(n) for i in range(n)]


def _crop(img, kotak):
    x1, y1, x2, y2 = kotak
    return img.crop(kotak) if isinstance(img, Image.Image) else img[y1:y2, x1:x2]


def _ukuran(img):
    return img.size if isinstance(img, Image.Image) else (img.shape[1], img.shape[0])


# ------------------------------------------------------------------ detektor
class YoloDetector:
    def __init__(self, model_path, peta=None):
        from ultralytics import YOLO  # import di sini agar bagian lain bisa diuji tanpa ultralytics
        self.model = YOLO(model_path)
        n = self.model.names
        self.names = [n[k] for k in sorted(n)] if isinstance(n, dict) else list(n)
        self.peta = muat_peta() if peta is None else peta
        self.tracker_ok = True
        self.tta_ok = True

    def jenis(self, idx):
        nama = normal(self.names[int(idx)])
        return self.peta.get(nama, nama), nama

    def kelas_tak_dikenal(self):
        """Nama kelas model yang tidak bisa dipetakan ke 4 jenis (perlu ditambah di peta_kelas.json)."""
        return [normal(n) for n in self.names if self.peta.get(normal(n), normal(n)) not in KELAS]

    def _buat(self, r, dx=0, dy=0, ids=None):
        cls = r.boxes.cls.tolist()
        ids = ids if ids is not None else [None] * len(cls)
        hasil = []
        for xyxy, c, k, i in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), cls, ids):
            jenis, nama = self.jenis(k)
            box = (xyxy[0] + dx, xyxy[1] + dy, xyxy[2] + dx, xyxy[3] + dy)
            hasil.append(Deteksi(jenis, float(c), box, None if i is None else int(i), nama))
        return hasil

    def _prediksi(self, img, conf, imgsz, tta):
        if tta and self.tta_ok:
            try:
                return self.model.predict(img, conf=conf, imgsz=imgsz, augment=True, verbose=False)[0]
            except Exception:
                self.tta_ok = False          # model/versi tidak mendukung TTA -> lanjut tanpa TTA
        return self.model.predict(img, conf=conf, imgsz=imgsz, verbose=False)[0]

    def _saring(self, deteksi, p):
        return [d for d in deteksi if d.conf >= p.ambang(d.kelas)]

    def detect(self, img, conf=0.5, pengaturan=None):
        p = pengaturan or Pengaturan(conf=conf)
        if p.perbaiki_cahaya and isinstance(img, Image.Image):
            img = ImageOps.autocontrast(img, cutoff=1)
        cm = p.conf_min()
        hasil = self._buat(self._prediksi(img, cm, p.imgsz, p.tta))
        w, h = _ukuran(img)
        for kotak in potongan(w, h, p.potong, p.tumpang):
            hasil += self._buat(self._prediksi(_crop(img, kotak), cm, p.imgsz, p.tta), kotak[0], kotak[1])
        hasil = self._saring(hasil, p)
        if p.potong > 1 or p.lintas_jenis:
            hasil = gabung(hasil, p.gabung_iou, p.lintas_jenis)
        return hasil

    def track(self, frame, conf=0.5, pengaturan=None):
        """Deteksi + id pelacakan (ByteTrack) agar satu objek tidak dihitung berkali-kali antar frame."""
        p = pengaturan or Pengaturan(conf=conf)
        try:
            r = self.model.track(frame, conf=p.conf_min(), imgsz=p.imgsz, persist=True,
                                 tracker="bytetrack.yaml", verbose=False)[0]
        except Exception:
            self.tracker_ok = False          # tracker tidak tersedia -> pencatatan otomatis live nonaktif
            return self.detect(frame, pengaturan=replace(p, tta=False, potong=1, perbaiki_cahaya=False))
        n = len(r.boxes)
        ids = r.boxes.id.tolist() if r.boxes.id is not None else [None] * n
        if n and r.boxes.id is None:
            self.tracker_ok = False
        hasil = self._saring(self._buat(r, ids=ids), p)
        return gabung(hasil, p.gabung_iou, True) if p.lintas_jenis else hasil

    def reset_tracker(self):
        """Mulai sesi pelacakan baru (id objek dimulai dari awal)."""
        self.tracker_ok = True
        try:
            self.model.predictor = None
        except Exception:
            pass


def ringkas(deteksi):
    """Hitung objek per kelas; keempat kelas selalu ada (0 bila tidak terdeteksi)."""
    c = Counter(d.kelas for d in deteksi)
    return {k: c.get(k, 0) for k in KELAS} | {k: v for k, v in c.items() if k not in KELAS}


def bahan_terbanyak(deteksi):
    """Bahan anorganik yang paling sering terdeteksi (None bila model hanya punya kelas 'anorganik')."""
    c = Counter(d.bahan for d in deteksi if d.kelas == "anorganik" and d.bahan)
    return c.most_common(1)[0][0] if c else None


def gambar_kotak(img, deteksi):
    out = img.copy()
    d = ImageDraw.Draw(out)
    lw = max(2, out.width // 200)
    try:
        font = ImageFont.load_default(size=max(12, out.width // 40))
    except TypeError:
        font = ImageFont.load_default()
    for det in deteksi:
        warna = WARNA.get(det.kelas, "#3498db")
        d.rectangle(det.box, outline=warna, width=lw)
        rinci = f" ({det.nama})" if det.nama and det.nama != det.kelas else ""
        teks = f"{LABEL.get(det.kelas, det.kelas)}{rinci} {det.conf:.2f}"
        x1, y1 = det.box[0], det.box[1]
        tb = d.textbbox((x1, y1), teks, font=font)
        d.rectangle((tb[0], tb[1] - 2, tb[2] + 4, tb[3] + 2), fill=warna)
        d.text((x1 + 2, y1), teks, fill="white", font=font)
    return out
