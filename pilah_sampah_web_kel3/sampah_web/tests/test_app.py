"""Uji aplikasi Streamlit end-to-end dengan stub model. Jalankan: python tests/test_app.py
(Akan membuat dan menghapus pencatatan_sampah.db uji di folder app; jangan jalankan bila sudah punya data penting.)"""
import io, sys
from unittest import mock
from pathlib import Path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(Path(__file__).parent / "stub_ultralytics")); sys.path.insert(0, str(ROOT))
from PIL import Image
from streamlit.testing.v1 import AppTest
from db import Pencatatan  # noqa

buf = io.BytesIO(); Image.new("RGB", (320, 240), (200, 220, 200)).save(buf, "PNG")
class FakeFile:
    name = "x.png"; type = "image/png"
    def getvalue(self): return buf.getvalue()
    def read(self): return buf.getvalue()

# 1) tanpa foto: semua tab harus tampil tanpa error
at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
assert not at.exception, at.exception
print("tanpa foto OK; tab:", [t.label for t in at.tabs])

# 2) dengan foto
with mock.patch("streamlit.file_uploader", return_value=FakeFile()):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception, at.exception
    db = Pencatatan()
    print("setelah scan 1:", db.hitung_per_kelas(), "scan:", db.jumlah_scan())
    assert db.hitung_per_kelas() == {"organik":1,"anorganik":1,"residu":1,"b3":1} and db.jumlah_scan() == 1
    subs = [s.value for s in at.subheader]
    print("subheader:", subs)
    assert any("Organik" in s for s in subs) and any("Anorganik" in s for s in subs)
    assert not any("Residu" in s or "B3" in s for s in subs)   # residu & b3 tanpa panel tambahan
    # interaksi widget (rerun) tidak boleh menggandakan catatan
    at.number_input(key="scan_kg_organik").set_value(5.0).run()
    at.selectbox(key="scan_bahan_anorganik").set_value("Kaleng aluminium").run()
    assert not at.exception, at.exception
    assert Pencatatan().jumlah_scan() == 1, "rerun menggandakan catatan!"
    print("rerun tidak menggandakan catatan OK")
    # nilai kalkulator
    vals = {m.label: m.value for m in at.metric}
    print({k: v for k, v in vals.items() if "kompos" in k.lower() or "pengepul" in k.lower() or "bank" in k.lower()})
    # undo
    for b in at.button:
        if b.label == "Batalkan pencatatan":
            b.click().run(); break
    assert Pencatatan().jumlah_scan() == 0
    print("batalkan pencatatan OK")
# 3) tab pencatatan dengan data
Pencatatan().catat_scan("z", "Kamera", [("organik", .9), ("b3", .8)])
at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
assert not at.exception, at.exception
print("metrik pencatatan:", [(m.label, m.value) for m in at.metric][:5])
print("SEMUA UJI APP LULUS")
