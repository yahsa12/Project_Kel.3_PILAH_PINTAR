"""Konfigurasi harga & perhitungan nilai guna (bank sampah, pengepul, kompos).

Nilai DEFAULT merupakan perkiraan dari berita/jurnal 2023-2026. Perubahan dari
aplikasi disimpan ke harga.json.
"""
import copy
import json
from pathlib import Path

CONFIG_PATH = Path(__file__).parent / "harga.json"

DEFAULT = {
    "faktor_bank_sampah": 0.8,   # ASUMSI: harga setor bank sampah = 80% harga pengepul. Ubah sesuai bank sampah setempat.
    # Rp per kg (min, max) di tingkat pengepul + "gram": ASUMSI berat rata-rata 1 pcs (untuk hitung per pcs)
    "anorganik": [
        {"bahan": "Botol plastik PET (bersih)", "min": 2000, "max": 5000, "gram": 20},
        {"bahan": "Plastik campur / gabrukan", "min": 600, "max": 1500, "gram": 5},
        {"bahan": "Kertas (koran/HVS)", "min": 1500, "max": 3000, "gram": 10},
        {"bahan": "Kardus", "min": 1000, "max": 2500, "gram": 200},
        {"bahan": "Kaleng aluminium", "min": 15000, "max": 27000, "gram": 15},
        {"bahan": "Besi", "min": 3000, "max": 5000, "gram": 100},
        {"bahan": "Botol kaca", "min": 200, "max": 800, "gram": 250},
    ],
    "kompos": {
        "rendemen_min": 0.30,    # kompos matang kira-kira 30-40% dari berat bahan (penyusutan >= 60%)
        "rendemen_max": 0.40,
        "harga_min": 1000,       # Rp per kg kompos (perkiraan, sesuaikan harga lokal)
        "harga_max": 2500,
        "gram_per_pcs": 100,    # ASUMSI: 1 objek organik (kulit buah, sisa makanan, daun) rata-rata 100 g
    },
}


def load_config(path=CONFIG_PATH):
    path = Path(path)
    cfg = copy.deepcopy(DEFAULT)
    if path.exists():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            cfg.update({k: v for k, v in saved.items() if k in cfg})
        except Exception:
            pass
    # harga.json lama belum punya berat per pcs: isi dari bawaan (atau 50 g untuk bahan baru)
    bawaan = {i["bahan"]: i.get("gram", 50) for i in DEFAULT["anorganik"]}
    for i in cfg["anorganik"]:
        if not _angka_ok(i.get("gram")):
            i["gram"] = bawaan.get(i["bahan"], 50)
    for k, v in DEFAULT["kompos"].items():
        cfg["kompos"].setdefault(k, v)
    return cfg


def _angka_ok(x):
    try:
        return float(x) > 0
    except (TypeError, ValueError):
        return False


def save_config(cfg, path=CONFIG_PATH):
    Path(path).write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


def rp(x):
    """Format rupiah: 12500 -> 'Rp12.500'."""
    return "Rp" + f"{round(x):,}".replace(",", ".")


def hitung_anorganik(cfg, bahan, kg):
    """Perkiraan nilai untuk `kg` bahan: pengepul (min-max) dan bank sampah (min-max)."""
    item = next((i for i in cfg["anorganik"] if i["bahan"] == bahan), None)
    if item is None:
        raise ValueError(f"Bahan tidak dikenal: {bahan}")
    f = cfg["faktor_bank_sampah"]
    return {
        "pengepul_min": item["min"] * kg, "pengepul_max": item["max"] * kg,
        "bank_min": item["min"] * kg * f, "bank_max": item["max"] * kg * f,
    }


def hitung_kompos(cfg, kg):
    k = cfg["kompos"]
    kompos_min, kompos_max = kg * k["rendemen_min"], kg * k["rendemen_max"]
    return {
        "kompos_kg_min": kompos_min, "kompos_kg_max": kompos_max,
        "nilai_min": kompos_min * k["harga_min"], "nilai_max": kompos_max * k["harga_max"],
    }


# ---------------------------------------------------------------- per pcs
def hitung_anorganik_pcs(cfg, bahan, pcs):
    """Nilai per pcs dan total untuk `pcs` buah bahan, memakai asumsi berat per pcs (gram)."""
    item = next((i for i in cfg["anorganik"] if i["bahan"] == bahan), None)
    if item is None:
        raise ValueError(f"Bahan tidak dikenal: {bahan}")
    kg_pcs = float(item["gram"]) / 1000
    satu = hitung_anorganik(cfg, bahan, kg_pcs)
    hasil = {f"{k}_pcs": v for k, v in satu.items()}
    hasil.update({k: v * pcs for k, v in satu.items()})
    hasil.update(gram_pcs=float(item["gram"]), kg_total=kg_pcs * pcs)
    return hasil


def hitung_kompos_pcs(cfg, pcs):
    """Perkiraan kompos dan nilainya per pcs dan total untuk `pcs` objek organik."""
    kg_pcs = float(cfg["kompos"]["gram_per_pcs"]) / 1000
    satu = hitung_kompos(cfg, kg_pcs)
    hasil = {f"{k}_pcs": v for k, v in satu.items()}
    hasil.update({k: v * pcs for k, v in satu.items()})
    hasil.update(gram_pcs=kg_pcs * 1000, kg_total=kg_pcs * pcs)
    return hasil
