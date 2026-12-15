"""Pilah Pintar: aplikasi web deteksi jenis sampah, perhitungan nilai guna, dan pencatatan."""
import base64
import hashlib
import io
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import nilai_guna as ng
from db import Pencatatan
from dataclasses import replace

from detector import KELAS, LABEL, PRESET, WARNA, Pengaturan, YoloDetector, bahan_terbanyak, gambar_kotak, ringkas
from live import PenghitungLive, buka_kamera

ASSETS = Path(__file__).parent / "assets"
st.set_page_config(page_title="Pilah Pintar", page_icon=str(ASSETS / "icon.png"), layout="wide")

CSS = """
<style>
.block-container{padding-top:2.2rem;max-width:1250px}
footer{visibility:hidden}
/* hero */
.hero{display:flex;align-items:center;gap:20px;padding:20px 26px;border-radius:24px;margin-bottom:18px;
  background:linear-gradient(120deg,#1f8a4c 0%,#2e9e5b 55%,#5cc77d 100%);box-shadow:0 8px 24px rgba(31,138,76,.28)}
.hero img{width:74px;height:74px;border-radius:20px;box-shadow:0 4px 12px rgba(0,0,0,.25)}
.hero .t{font-size:2.3rem;font-weight:800;line-height:1.05;color:#fff;letter-spacing:-.5px}
.hero .t span{color:#c9f7b9}
.hero .s{color:#e8fbe9;font-weight:500;margin-top:6px;font-size:1.02rem}
.hero .badge{margin-left:auto;background:rgba(255,255,255,.2);color:#fff;font-weight:700;padding:6px 14px;
  border-radius:999px;font-size:.85rem;border:1px solid rgba(255,255,255,.35);white-space:nowrap}
/* tab berbentuk pil */
div[role="tablist"]{gap:8px;border-bottom:none!important}
[data-testid="stTab"],button[data-baseweb="tab"]{border-radius:999px!important;padding:8px 20px!important;background:rgba(127,127,127,.12)!important;height:auto!important}
[data-testid="stTab"][aria-selected="true"],button[data-baseweb="tab"][aria-selected="true"]{background:#2e9e5b!important}
[data-testid="stTab"][aria-selected="true"] *,button[data-baseweb="tab"][aria-selected="true"] *{color:#fff!important;font-weight:700}
div[data-baseweb="tab-highlight"],div[data-baseweb="tab-border"],[data-testid="stTabHighlight"],[data-testid="stTabBorder"]{display:none!important}
/* kartu angka */
.kartu{border-radius:18px;padding:14px 18px;background:rgba(127,127,127,.09);border:1px solid rgba(127,127,127,.22);
  border-left:7px solid var(--c);min-height:104px}
.kartu .label{opacity:.85;font-weight:600;font-size:.95rem}
.kartu .angka{font-size:2.4rem;font-weight:800;line-height:1.15}
.kartu .sub{opacity:.65;font-size:.8rem}
div[data-testid="stMetric"]{background:rgba(127,127,127,.09);border:1px solid rgba(127,127,127,.22);border-radius:16px;padding:12px 16px}
div[data-testid="stImage"] img{border-radius:16px}
.stButton>button,.stDownloadButton>button{border-radius:12px;font-weight:600}
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:18px}
.chip{display:inline-block;padding:6px 14px;border-radius:999px;color:#fff;font-weight:600;margin:0 8px 8px 0}
.leg{display:flex;align-items:center;gap:10px;margin:4px 0;font-weight:600}
.leg i{width:14px;height:14px;border-radius:50%;display:inline-block}
.kosong{border:2px dashed rgba(127,127,127,.35);border-radius:20px;padding:34px 20px;text-align:center;opacity:.9}
.kosong .big{font-size:2.6rem}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_data
def ikon_base64(ukuran=160):
    im = Image.open(ASSETS / "icon.png").convert("RGBA").resize((ukuran, ukuran))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def hero():
    st.markdown(
        f'''<div class="hero"><img src="data:image/png;base64,{ikon_base64()}">
        <div><div class="t">Pilah <span>Pintar</span></div>
        <div class="s">Deteksi jenis sampah · lihat nilai gunanya · catat otomatis</div></div>
        <div class="badge">YOLO26</div></div>''', unsafe_allow_html=True)


def kartu_html(label, angka, warna, sub=""):
    return (f'<div class="kartu" style="--c:{warna}"><div class="label">{label}</div>'
            f'<div class="angka">{angka}</div><div class="sub">{sub}</div></div>')


def kosong_html(ikon, judul, teks):
    return f'<div class="kosong"><div class="big">{ikon}</div><div><b>{judul}</b></div><div>{teks}</div></div>'


db = Pencatatan()
IKON = {"organik": "🌱", "anorganik": "♻️", "residu": "🗑️", "b3": "☣️"}


def chips_html(hitung):
    return "".join(
        f'<span class="chip" style="background:{WARNA[k]}">{IKON[k]} {LABEL[k]}: {hitung.get(k, 0)}</span>' for k in KELAS)


def chips(hitung):
    st.markdown(chips_html(hitung), unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat model...")
def muat_detektor(path):
    return YoloDetector(path)


# ---------------------------------------------------------------- panel nilai guna
def panel_organik(cfg, jumlah, p="scan"):
    with st.container(border=True):
        st.subheader(f"🌱 Organik: nilai guna ({jumlah} objek terdeteksi)")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Kompos**")
            st.write("Cocok dikomposkan: sisa sayur, kulit buah, nasi, daun, ampas kopi/teh.")
            st.write("Hindari untuk kompos rumahan: daging, tulang, minyak, dan olahan susu (bau dan mengundang lalat).")
            pcs = st.number_input("Jumlah sampah organik (pcs)", 0, 100000, int(jumlah), 1, key=f"{p}_pcs_organik_{jumlah}",
                                  help="Otomatis dari jumlah objek terdeteksi; ubah bila keliru.")
            h = ng.hitung_kompos_pcs(cfg, pcs)
            m1, m2 = st.columns(2)
            m1.metric("Nilai kompos per pcs", f"{ng.rp(h['nilai_min_pcs'])} - {ng.rp(h['nilai_max_pcs'])}")
            m2.metric(f"Total {pcs} pcs", f"{ng.rp(h['nilai_min'])} - {ng.rp(h['nilai_max'])}")
            st.caption(f"Asumsi 1 pcs ≈ {h['gram_pcs']:.0f} g, jadi kompos jadi ≈ "
                       f"{h['kompos_kg_min'] * 1000:.0f} - {h['kompos_kg_max'] * 1000:.0f} g untuk {pcs} pcs.")
        with c2:
            st.markdown("**Pemanfaatan lain**")
            st.write("- **Pupuk organik cair (POC)** dari fermentasi sisa sayur dan buah.")
            st.write("- **Maggot BSF** untuk mengurai sisa makanan sekaligus pakan ternak.")
            st.write("- **Biogas** untuk sisa organik dalam jumlah besar.")
            st.caption("Perkiraan kompos memakai berat per pcs, rendemen, dan harga di tab Harga. Angkanya bisa kamu sesuaikan.")


def panel_anorganik(cfg, jumlah, p="scan", bahan_awal=None):
    with st.container(border=True):
        st.subheader(f"♻️ Anorganik: bank sampah & pengepul ({jumlah} objek terdeteksi)")
        bahan_list = [i["bahan"] for i in cfg["anorganik"]]
        c1, c2 = st.columns(2)
        idx = bahan_list.index(bahan_awal) if bahan_awal in bahan_list else 0
        bahan = c1.selectbox("Jenis bahan", bahan_list, index=idx, key=f"{p}_bahan_anorganik")
        pcs = c2.number_input("Jumlah (pcs)", 0, 100000, int(jumlah), 1, key=f"{p}_pcs_anorganik_{jumlah}",
                              help="Otomatis dari jumlah objek terdeteksi; ubah bila keliru.")
        h = ng.hitung_anorganik_pcs(cfg, bahan, pcs)
        m1, m2 = st.columns(2)
        m1.metric("Pengepul per pcs", f"{ng.rp(h['pengepul_min_pcs'])} - {ng.rp(h['pengepul_max_pcs'])}")
        m2.metric("Bank sampah per pcs", f"{ng.rp(h['bank_min_pcs'])} - {ng.rp(h['bank_max_pcs'])}")
        m3, m4 = st.columns(2)
        m3.metric(f"Total ke pengepul ({pcs} pcs)", f"{ng.rp(h['pengepul_min'])} - {ng.rp(h['pengepul_max'])}")
        m4.metric(f"Total ke bank sampah ({pcs} pcs)", f"{ng.rp(h['bank_min'])} - {ng.rp(h['bank_max'])}")
        f = cfg["faktor_bank_sampah"]
        tabel = pd.DataFrame([{
            "Bahan": i["bahan"],
            "Berat/pcs": f"{float(i['gram']):.0f} g",
            "Pengepul (Rp/pcs)": f"{ng.rp(i['min'] * i['gram'] / 1000)} - {ng.rp(i['max'] * i['gram'] / 1000)}",
            "Bank sampah (Rp/pcs)": f"{ng.rp(i['min'] * f * i['gram'] / 1000)} - {ng.rp(i['max'] * f * i['gram'] / 1000)}",
        } for i in cfg["anorganik"]])
        st.dataframe(tabel, hide_index=True)
        st.caption(("Bahan dipilih otomatis dari hasil deteksi; ganti bila keliru. " if bahan_awal else
                    "Model hanya mengenali 'anorganik', jadi jenis bahannya kamu pilih sendiri. ")
                   + "Harga per pcs = harga per kg × asumsi berat 1 pcs. Semuanya perkiraan dan bisa diubah di tab Harga.")


# ---------------------------------------------------------------- tab scan
def tab_scan(cfg, model_path, pengaturan):
    sumber = st.radio("Sumber foto", ["Upload foto", "Kamera"], horizontal=True)
    if sumber == "Upload foto":
        file = st.file_uploader("Pilih foto sampah", type=["jpg", "jpeg", "png"])
    else:
        file = st.camera_input("Ambil foto sampah")
    if file is None:
        st.markdown(kosong_html("📷", "Belum ada foto", "Upload atau ambil foto sampah untuk mulai mendeteksi. Hasil scan otomatis tercatat."),
                    unsafe_allow_html=True)
        return

    try:
        detektor = muat_detektor(model_path)
    except Exception as e:
        st.error(f"Model tidak bisa dimuat dari '{model_path}': {e}")
        return

    asing = detektor.kelas_tak_dikenal()
    if asing:
        st.info("Kelas model ini belum dipetakan ke 4 jenis sampah: " + ", ".join(asing)
                + ". Tambahkan ke `peta_kelas.json`, misal {\"" + asing[0] + "\": \"anorganik\"}.")

    data = file.getvalue()
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    with st.spinner("Mendeteksi..."):
        deteksi = detektor.detect(img, pengaturan=pengaturan)
    hitung = ringkas(deteksi)

    st.image(gambar_kotak(img, deteksi), caption=f"{len(deteksi)} objek terdeteksi")
    chips(hitung)

    # pencatatan otomatis: sekali per foto agar rerun Streamlit tidak menggandakan data
    h = hashlib.md5(data).hexdigest()
    if st.session_state.get("hash_terakhir") != h:
        sid = db.catat_scan(h, sumber, [(d.kelas, d.conf) for d in deteksi])
        st.session_state.update(hash_terakhir=h, id_terakhir=sid)
    sid = st.session_state.get("id_terakhir")
    if sid is not None:
        c1, c2, c3 = st.columns([2, 1, 1])
        c1.success(f"✅ Tercatat otomatis (scan #{sid}).")
        if c2.button("Perbarui dengan hasil ini", help="Dipakai bila kamu mengubah confidence setelah foto tercatat."):
            db.hapus_scan(sid)
            st.session_state.id_terakhir = db.catat_scan(h, sumber, [(d.kelas, d.conf) for d in deteksi])
            st.rerun()
        if c3.button("Batalkan pencatatan"):
            db.hapus_scan(sid)
            st.session_state.id_terakhir = None
            st.rerun()
    else:
        st.warning("Pencatatan scan ini dibatalkan. Upload ulang atau klik tombol di bawah untuk mencatat kembali.")
        if st.button("Catat scan ini"):
            st.session_state.id_terakhir = db.catat_scan(h, sumber, [(d.kelas, d.conf) for d in deteksi])
            st.rerun()

    if not deteksi:
        st.warning("Tidak ada sampah terdeteksi. Coba mode deteksi **Maksimal** di sidebar, turunkan confidence, "
                   "atau ambil foto lebih dekat dengan cahaya cukup.")
    if pengaturan.tta and not detektor.tta_ok:
        st.caption("TTA tidak didukung model/versi ultralytics ini, jadi dilewati.")
    # residu & B3: tidak ada panel tambahan (cukup label dan pencatatan di atas)
    if hitung["organik"] > 0:
        panel_organik(cfg, hitung["organik"])
    if hitung["anorganik"] > 0:
        panel_anorganik(cfg, hitung["anorganik"], bahan_awal=bahan_terbanyak(deteksi))


# ---------------------------------------------------------------- tab webcam live
def tab_live(cfg, model_path, pengaturan):
    st.write("Webcam dibaca oleh **komputer yang menjalankan aplikasi ini**, jadi jalankan `streamlit run app.py` "
             "di laptopmu sendiri (bukan di Colab atau server). Letakkan sampah satu per satu di depan kamera.")
    c1, c2 = st.columns([2, 2])
    sumber = c1.text_input("Sumber kamera", "0", help="0 = webcam utama, 1 = kamera kedua, atau path file video untuk uji coba")
    stabil = c2.slider("Terlihat berapa frame sebelum dicatat", 2, 15, 4,
                       help="Makin besar makin sedikit salah catat, tapi makin lambat tercatat.")
    st.caption(f"Deteksi live memakai ukuran gambar {pengaturan.imgsz} px dan confidence {pengaturan.conf:.2f}. "
               "Kalau patah-patah, pilih mode Cepat di sidebar.")
    jalan = st.toggle("▶ Jalankan webcam", key="live_on")
    ph_img, ph_chip, ph_info = st.empty(), st.empty(), st.empty()

    if jalan:
        import cv2
        try:
            detektor = muat_detektor(model_path)
        except Exception as e:
            st.error(f"Model tidak bisa dimuat dari '{model_path}': {e}")
            return
        cap = buka_kamera(sumber)
        if not cap.isOpened():
            st.error(f"Kamera/video '{sumber}' tidak bisa dibuka. Coba sumber 1, tutup aplikasi lain yang memakai kamera, "
                     "atau cek izin kamera di sistem operasi.")
            return
        detektor.reset_tracker()
        sid = db.mulai_sesi("Webcam live")
        pl = PenghitungLive(db, sid, stabil)
        n, t0, peringatan = 0, time.time(), False
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    ph_info.info("Video selesai atau kamera berhenti memberi gambar. Matikan lalu nyalakan lagi untuk mengulang.")
                    break
                dets = detektor.track(frame, pengaturan=pengaturan)
                pl.proses(dets)
                if not detektor.tracker_ok and not peringatan:
                    st.warning("Pelacak objek tidak aktif, jadi pencatatan otomatis live dimatikan. Pakai tab Scan Foto untuk mencatat.")
                    peringatan = True
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                from PIL import Image as _Img
                ph_img.image(gambar_kotak(_Img.fromarray(rgb), dets))
                ph_chip.markdown(chips_html(pl.hitung), unsafe_allow_html=True)
                n += 1
                ph_info.caption(f"≈ {n / max(time.time() - t0, 1e-6):.1f} FPS | objek tercatat sesi ini: {sum(pl.hitung.values())}")
        finally:
            cap.release()
            if sum(pl.hitung.values()) == 0:
                db.hapus_scan(sid)       # sesi kosong tidak perlu disimpan
            st.session_state["live_hitung"] = dict(pl.hitung)
    else:
        ringkasan = st.session_state.get("live_hitung")
        if not ringkasan:
            st.info("Nyalakan toggle di atas untuk mulai. Hasil tercatat otomatis di tab Pencatatan.")
            return
        st.markdown("**Ringkasan sesi webcam terakhir**")
        chips(ringkasan)
        if ringkasan.get("organik", 0) > 0:
            panel_organik(cfg, ringkasan["organik"], p="live")
        if ringkasan.get("anorganik", 0) > 0:
            panel_anorganik(cfg, ringkasan["anorganik"], p="live")


# ---------------------------------------------------------------- tab pencatatan
def tab_pencatatan():
    rentang = st.radio("Rentang waktu", ["Hari ini", "7 hari", "30 hari", "Semua"], horizontal=True, index=3)
    since = {"Hari ini": date.today(), "7 hari": date.today() - timedelta(days=6),
             "30 hari": date.today() - timedelta(days=29), "Semua": None}[rentang]
    since = since.isoformat() if since else None

    hitung = db.hitung_per_kelas(since)
    cols = st.columns(5)
    for col, k in zip(cols, KELAS):
        col.markdown(kartu_html(f"{IKON[k]} {LABEL[k]}", hitung[k], WARNA[k]), unsafe_allow_html=True)
    cols[4].markdown(kartu_html("📊 Total objek", sum(hitung.values()), "#3b82f6", f"dari {db.jumlah_scan(since)} kali scan"),
                     unsafe_allow_html=True)
    st.write("")

    if sum(hitung.values()) == 0:
        st.markdown(kosong_html("📭", "Belum ada data pada rentang ini", "Lakukan scan di tab Scan Foto atau Webcam Live."),
                    unsafe_allow_html=True)
    else:
        st.markdown("**Jumlah per jenis sampah**")
        warna = [WARNA[k] for k in KELAS]
        total = pd.DataFrame({LABEL[k]: [hitung[k]] for k in KELAS}, index=["Total"])
        st.bar_chart(total, color=warna, stack=False)
        harian = db.harian(since)
        if harian:
            df = pd.DataFrame(harian, columns=["tanggal", "kelas", "jumlah"]).pivot_table(
                index="tanggal", columns="kelas", values="jumlah", aggfunc="sum", fill_value=0)
            df = df.reindex(columns=KELAS, fill_value=0).rename(columns=LABEL)
            st.markdown("**Per hari**")
            st.bar_chart(df, color=warna)
        st.markdown("**Riwayat scan terbaru**")
        riwayat = pd.DataFrame(db.scan_terbaru(30, since)).rename(columns={k: LABEL[k] for k in KELAS})
        st.dataframe(riwayat, hide_index=True)

    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Unduh CSV", db.ekspor_csv(since), "pencatatan_sampah.csv", "text/csv")
    with c2.expander("Hapus semua catatan"):
        if st.checkbox("Saya yakin ingin menghapus seluruh catatan"):
            if st.button("Hapus semua"):
                db.reset()
                st.session_state.pop("id_terakhir", None)
                st.session_state.pop("hash_terakhir", None)
                st.rerun()


# ---------------------------------------------------------------- tab harga
def tab_harga(cfg):
    st.write("Angka bawaan hanyalah **perkiraan awal** dari berita dan jurnal 2023-2026. "
             "Harga asli berbeda tiap daerah dan berubah-ubah. Sesuaikan dengan harga pengepul atau bank sampah di tempatmu.")
    st.markdown("**Harga anorganik (Rp per kg, tingkat pengepul) dan berat rata-rata 1 pcs (gram)**")
    st.caption("Harga per pcs di hasil scan = harga per kg × berat 1 pcs. Contoh: botol PET 600 ml ≈ 20 g, kaleng minuman ≈ 15 g.")
    df = st.data_editor(pd.DataFrame(cfg["anorganik"])[["bahan", "min", "max", "gram"]]
                        .rename(columns={"bahan": "Bahan", "min": "Min", "max": "Maks", "gram": "Gram/pcs"}),
                        num_rows="dynamic", hide_index=True, key="edit_harga")
    faktor = st.slider("Harga bank sampah = berapa % dari harga pengepul (asumsi)", 0.3, 1.2, float(cfg["faktor_bank_sampah"]), 0.05)

    st.markdown("**Kompos**")
    k = cfg["kompos"]
    c1, c2, c3, c4, c5 = st.columns(5)
    r_min = c1.number_input("Rendemen min", 0.05, 1.0, float(k["rendemen_min"]), 0.05)
    r_max = c2.number_input("Rendemen maks", 0.05, 1.0, float(k["rendemen_max"]), 0.05)
    h_min = c3.number_input("Harga kompos min (Rp/kg)", 0, 100000, int(k["harga_min"]), 100)
    h_max = c4.number_input("Harga kompos maks (Rp/kg)", 0, 100000, int(k["harga_max"]), 100)
    g_pcs = c5.number_input("Berat 1 pcs organik (gram)", 1, 100000, int(k["gram_per_pcs"]), 10)

    if st.button("💾 Simpan harga"):
        baru = df.dropna(subset=["Bahan"]).rename(columns={"Bahan": "bahan", "Min": "min", "Maks": "max", "Gram/pcs": "gram"})
        cfg["anorganik"] = [{"bahan": str(r.bahan), "min": float(r.min), "max": float(r.max),
                             "gram": float(r.gram) if pd.notna(r.gram) and r.gram > 0 else 50.0} for r in baru.itertuples()]
        cfg["faktor_bank_sampah"] = faktor
        cfg["kompos"] = {"rendemen_min": r_min, "rendemen_max": r_max, "harga_min": h_min, "harga_max": h_max,
                        "gram_per_pcs": g_pcs}
        ng.save_config(cfg)
        st.success("Harga tersimpan.")
        st.rerun()


hero()
cfg = ng.load_config()
try:
    st.logo(str(ASSETS / "logo.png"), icon_image=str(ASSETS / "icon.png"), size="large")
except Exception:      # versi Streamlit lama tidak punya st.logo
    pass
st.sidebar.markdown("### ⚙️ Pengaturan")
model_path = st.sidebar.text_input("Path model YOLO26 (.pt)", "best.pt")
mode = st.sidebar.radio("Mode deteksi", list(PRESET), index=1, horizontal=True,
                        help="Cepat: 640 px. Seimbang: 960 px (objek kecil lebih terlihat). "
                             "Maksimal: 1280 px + TTA + potong gambar 2x2 + perbaiki cahaya (paling teliti, paling lambat). "
                             "Webcam live hanya memakai ukuran gambar dan confidence.")
dasar = PRESET[mode]
conf = st.sidebar.slider("Confidence", 0.05, 0.9, dasar.conf, 0.05, key=f"conf_{mode}",
                         help="Makin tinggi makin ketat: lebih sedikit salah deteksi, tapi lebih banyak objek terlewat.")
with st.sidebar.expander("Pengaturan lanjutan"):
    imgsz = st.select_slider("Ukuran gambar ke model (px)", [480, 640, 800, 960, 1120, 1280, 1600], dasar.imgsz,
                             key=f"imgsz_{mode}", help="Lebih besar = objek kecil lebih terdeteksi, tapi lebih lambat.")
    potong = st.select_slider("Potong foto", [1, 2, 3], dasar.potong, key=f"potong_{mode}",
                              format_func=lambda n: "tidak" if n == 1 else f"{n}x{n}",
                              help="Foto dipotong jadi beberapa bagian lalu dideteksi satu-satu. Bagus untuk tumpukan sampah / banyak objek kecil.")
    tta = st.checkbox("TTA (augmentasi saat deteksi)", dasar.tta, key=f"tta_{mode}")
    cahaya = st.checkbox("Perbaiki cahaya (auto-kontras)", dasar.perbaiki_cahaya, key=f"cahaya_{mode}")
    lintas = st.checkbox("Satu benda = satu label", True, key="lintas",
                         help="Bila satu benda mendapat dua label (misal organik dan residu), ambil yang paling yakin.")
    conf_kelas = {}
    if st.checkbox("Atur confidence per jenis", key="pakai_conf_kelas",
                   help="Misalnya turunkan B3 agar baterai kecil tidak terlewat."):
        for k in KELAS:
            conf_kelas[k] = st.slider(f"{LABEL[k]}", 0.05, 0.9, conf, 0.05, key=f"conf_kelas_{k}")
pengaturan = replace(dasar, conf=conf, imgsz=imgsz, potong=potong, tta=tta, perbaiki_cahaya=cahaya,
                     lintas_jenis=lintas, conf_kelas=conf_kelas)
st.sidebar.markdown("---")
st.sidebar.markdown("**Jenis sampah**")
st.sidebar.markdown("".join(f'<div class="leg"><i style="background:{WARNA[k]}"></i>{IKON[k]} {LABEL[k]}</div>' for k in KELAS),
                    unsafe_allow_html=True)
t1, t2, t3, t4 = st.tabs(["📷 Scan Foto", "🎥 Webcam Live", "📒 Pencatatan", "💰 Harga"])
with t1:
    tab_scan(cfg, model_path, pengaturan)
with t3:
    tab_pencatatan()
with t4:
    tab_harga(cfg)
with t2:   # diisi terakhir: loop webcam memblokir skrip, jadi tab lain harus sudah tergambar
    tab_live(cfg, model_path, pengaturan)
