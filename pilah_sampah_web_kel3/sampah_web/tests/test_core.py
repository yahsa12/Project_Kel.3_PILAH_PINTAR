"""Uji logika inti (pakai stub model, bukan YOLO asli). Jalankan:  python tests/test_core.py"""
import sys, tempfile, os
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent / "stub_ultralytics"))   # stub model, bukan YOLO asli
import nilai_guna as ng
from db import Pencatatan
from detector import YoloDetector, ringkas, gambar_kotak, Deteksi, Pengaturan, PRESET, gabung, potongan, bahan_terbanyak
from live import PenghitungLive

def test_nilai_guna():
    cfg = ng.load_config(Path(tempfile.mkdtemp()) / "tidak_ada.json")
    h = ng.hitung_anorganik(cfg, "Kardus", 10)
    assert (h["pengepul_min"], h["pengepul_max"]) == (10000, 25000), h
    assert abs(h["bank_min"] - 8000) < 1e-6 and abs(h["bank_max"] - 20000) < 1e-6, h
    k = ng.hitung_kompos(cfg, 10)
    assert abs(k["kompos_kg_min"] - 3.0) < 1e-9 and abs(k["kompos_kg_max"] - 4.0) < 1e-9, k
    assert ng.rp(12500) == "Rp12.500" and ng.rp(1234567) == "Rp1.234.567"
    p = Path(tempfile.mkdtemp()) / "h.json"
    cfg["faktor_bank_sampah"] = 0.5
    ng.save_config(cfg, p)
    assert ng.load_config(p)["faktor_bank_sampah"] == 0.5
    try:
        ng.hitung_anorganik(cfg, "bahan_aneh", 1); assert False
    except ValueError:
        pass
    print("OK nilai_guna")

def test_db():
    db = Pencatatan(Path(tempfile.mkdtemp()) / "t.db")
    assert db.hitung_per_kelas() == {"organik": 0, "anorganik": 0, "residu": 0, "b3": 0}
    s1 = db.catat_scan("h1", "Upload foto", [("organik", .9), ("organik", .8), ("b3", .7)], waktu="2026-12-01T10:00:00")
    s2 = db.catat_scan("h2", "Kamera", [("residu", .6), ("anorganik", .9)], waktu="2026-12-05T09:00:00")
    s3 = db.catat_scan("h3", "Kamera", [], waktu="2026-12-05T09:30:00")
    assert db.hitung_per_kelas() == {"organik": 2, "anorganik": 1, "residu": 1, "b3": 1}
    assert db.hitung_per_kelas("2026-12-05") == {"organik": 0, "anorganik": 1, "residu": 1, "b3": 0}
    assert db.jumlah_scan() == 3 and db.jumlah_scan("2026-12-05") == 2
    assert ("2026-12-01", "organik", 2) in db.harian()
    terbaru = db.scan_terbaru(10)
    assert terbaru[0]["id"] == s3 and terbaru[1]["residu"] == 1
    csv_text = db.ekspor_csv()
    assert csv_text.splitlines()[0] == "scan_id,waktu,sumber,kelas,confidence" and len(csv_text.splitlines()) == 6
    db.hapus_scan(s1)
    assert db.hitung_per_kelas()["organik"] == 0 and db.jumlah_scan() == 2   # deteksi ikut terhapus (cascade)
    db.reset()
    assert db.jumlah_scan() == 0 and sum(db.hitung_per_kelas().values()) == 0
    print("OK db")

def test_detector_pipeline():
    det = YoloDetector("model_palsu.pt")
    img = Image.new("RGB", (320, 240), "white")
    hasil = det.detect(img, conf=0.5)
    assert [d.kelas for d in hasil] == ["organik", "anorganik", "residu", "b3"]   # 'B3' dinormalkan ke 'b3'
    assert ringkas(hasil) == {"organik": 1, "anorganik": 1, "residu": 1, "b3": 1}
    assert ringkas([]) == {"organik": 0, "anorganik": 0, "residu": 0, "b3": 0}
    out = gambar_kotak(img, hasil)
    assert out.size == img.size and out.tobytes() != img.tobytes()
    out.save("/tmp/anotasi_uji.png")
    print("OK detector")

def test_live():
    db = Pencatatan(Path(tempfile.mkdtemp()) / "t.db")
    det = YoloDetector("model_palsu.pt")
    img = Image.new("RGB", (320, 240), "white")
    sid = db.mulai_sesi("Webcam live")
    pl = PenghitungLive(db, sid, stabil=3)
    jumlah_baru = []
    for _ in range(10):                       # 10 frame, objek yang sama (id 1-4)
        jumlah_baru.append(len(pl.proses(det.track(img, 0.5))))
    assert jumlah_baru == [0, 0, 4, 0, 0, 0, 0, 0, 0, 0], jumlah_baru   # tiap objek dicatat SEKALI setelah 3 frame
    assert db.hitung_per_kelas() == {"organik": 1, "anorganik": 1, "residu": 1, "b3": 1}
    assert db.scan_terbaru(1)[0]["total"] == 4 and db.jumlah_scan() == 1
    # id baru = objek baru
    pl.proses([Deteksi("organik", .8, (0, 0, 5, 5), id=99)] * 3)
    assert db.hitung_per_kelas()["organik"] == 2
    # kelas dipilih berdasarkan suara terbanyak untuk satu id
    pl2 = PenghitungLive(db, db.mulai_sesi("x"), stabil=3)
    pl2.proses([Deteksi("residu", .6, (0, 0, 5, 5), id=7)])
    pl2.proses([Deteksi("organik", .7, (0, 0, 5, 5), id=7)])
    pl2.proses([Deteksi("organik", .9, (0, 0, 5, 5), id=7)])
    assert pl2.hitung == {"organik": 1}
    # tanpa id (tracker mati): tidak ada pencatatan otomatis
    det2 = YoloDetector("noid.pt")
    pl3 = PenghitungLive(db, db.mulai_sesi("y"), stabil=1)
    assert pl3.proses(det2.track(img, 0.5)) == [] and det2.tracker_ok is False
    # tracker error -> fallback ke deteksi biasa
    det3 = YoloDetector("rusak.pt")
    hasil = det3.track(img, 0.5)
    assert len(hasil) == 4 and det3.tracker_ok is False and all(d.id is None for d in hasil)
    det3.reset_tracker(); assert det3.tracker_ok is True
    print("OK live")

def test_peningkatan_deteksi():
    img = Image.new("RGB", (320, 240), "white")
    det = YoloDetector("model_palsu.pt")
    # confidence per jenis: b3 (0.66) lolos bila ambang b3 diturunkan, residu (0.77) disaring bila dinaikkan
    p = Pengaturan(conf=0.7, conf_kelas={"b3": 0.5, "residu": 0.8})
    assert sorted(d.kelas for d in det.detect(img, pengaturan=p)) == ["anorganik", "b3", "organik"]
    # potong 2x2: kotak dari potongan dipindah ke koordinat foto asli & tetap di dalam foto
    hasil = det.detect(img, pengaturan=Pengaturan(conf=0.3, potong=2))
    assert hasil and all(0 <= d.box[0] < d.box[2] <= 320 + 290 for d in hasil)
    kot = potongan(320, 240, 2, 0.2)
    assert len(kot) == 4 and kot[0][:2] == (0, 0) and kot[-1][2:] == (320, 240)
    assert potongan(320, 240, 1) == []
    # preset Maksimal jalan (TTA + potong + cahaya) dan TTA yang tak didukung jatuh ke mode biasa
    assert det.detect(img, pengaturan=PRESET["Maksimal"])
    d2 = YoloDetector("nota.pt")
    assert len(d2.detect(img, pengaturan=Pengaturan(tta=True))) == 4 and d2.tta_ok is False
    # gabung: dua label untuk satu benda -> satu (paling yakin); benda berbeda tetap
    a = Deteksi("organik", .9, (0, 0, 100, 100)); b = Deteksi("residu", .6, (5, 5, 100, 100))
    c = Deteksi("b3", .5, (200, 200, 250, 250)); pecahan = Deteksi("organik", .4, (10, 10, 50, 50))
    assert gabung([b, a, c, pecahan]) == [a, c]
    assert len(gabung([a, b], lintas_jenis=False)) == 2
    # peta kelas: model dengan kelas rinci dipetakan ke 4 jenis + bahan anorganik terisi otomatis
    d3 = YoloDetector("rinci.pt")
    h3 = d3.detect(img, pengaturan=Pengaturan(conf=0.3))
    assert [d.kelas for d in h3] == ["organik", "anorganik", "residu", "b3"], [d.kelas for d in h3]
    assert bahan_terbanyak(h3) == "Botol plastik PET (bersih)" and d3.kelas_tak_dikenal() == []
    assert bahan_terbanyak(det.detect(img)) is None
    # live memakai pengaturan juga
    assert len(det.track(img, pengaturan=Pengaturan(conf=0.8))) == 2
    print("OK peningkatan deteksi")

if __name__ == "__main__":
    test_nilai_guna(); test_db(); test_detector_pipeline(); test_live(); test_peningkatan_deteksi()
    print("SEMUA UJI LULUS")
