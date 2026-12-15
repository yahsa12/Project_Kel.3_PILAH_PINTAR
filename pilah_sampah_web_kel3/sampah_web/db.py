"""Pencatatan digital (SQLite): setiap scan dan setiap objek yang terdeteksi."""
import csv
import io
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).parent / "pencatatan_sampah.db"
KELAS = ["organik", "anorganik", "residu", "b3"]


class Pencatatan:
    def __init__(self, path=DB_PATH):
        self.path = str(path)
        with closing(self._conn()) as c, c:
            c.executescript("""
                CREATE TABLE IF NOT EXISTS scan(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    waktu TEXT NOT NULL, hash TEXT, sumber TEXT, total INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS deteksi(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scan_id INTEGER NOT NULL REFERENCES scan(id) ON DELETE CASCADE,
                    kelas TEXT NOT NULL, conf REAL);
                CREATE INDEX IF NOT EXISTS idx_deteksi_scan ON deteksi(scan_id);
            """)

    def _conn(self):
        c = sqlite3.connect(self.path)
        c.execute("PRAGMA foreign_keys = ON")
        return c

    # ---- menulis -------------------------------------------------------
    def catat_scan(self, hash_gambar, sumber, deteksi, waktu=None):
        """deteksi: list of (kelas, conf). Mengembalikan id scan."""
        waktu = waktu or datetime.now().isoformat(timespec="seconds")
        with closing(self._conn()) as c, c:
            cur = c.execute("INSERT INTO scan(waktu, hash, sumber, total) VALUES (?,?,?,?)",
                            (waktu, hash_gambar, sumber, len(deteksi)))
            sid = cur.lastrowid
            c.executemany("INSERT INTO deteksi(scan_id, kelas, conf) VALUES (?,?,?)",
                          [(sid, k, float(p)) for k, p in deteksi])
        return sid

    def mulai_sesi(self, sumber, waktu=None):
        """Buat catatan scan kosong untuk sesi live; objek ditambah lewat tambah_deteksi."""
        return self.catat_scan(None, sumber, [], waktu)

    def tambah_deteksi(self, scan_id, kelas, conf):
        with closing(self._conn()) as c, c:
            c.execute("INSERT INTO deteksi(scan_id, kelas, conf) VALUES (?,?,?)", (scan_id, kelas, float(conf)))
            c.execute("UPDATE scan SET total = total + 1 WHERE id=?", (scan_id,))

    def hapus_scan(self, scan_id):
        with closing(self._conn()) as c, c:
            c.execute("DELETE FROM scan WHERE id=?", (scan_id,))

    def reset(self):
        with closing(self._conn()) as c, c:
            c.execute("DELETE FROM deteksi")
            c.execute("DELETE FROM scan")

    # ---- membaca -------------------------------------------------------
    @staticmethod
    def _where(since):
        return ("WHERE s.waktu >= ?", (since,)) if since else ("", ())

    def hitung_per_kelas(self, since=None):
        w, p = self._where(since)
        with closing(self._conn()) as c:
            rows = c.execute(f"SELECT d.kelas, COUNT(*) FROM deteksi d JOIN scan s ON s.id=d.scan_id {w} GROUP BY d.kelas", p).fetchall()
        hasil = {k: 0 for k in KELAS}
        for k, n in rows:
            hasil[k] = n
        return hasil

    def jumlah_scan(self, since=None):
        w, p = self._where(since)
        with closing(self._conn()) as c:
            return c.execute(f"SELECT COUNT(*) FROM scan s {w}", p).fetchone()[0]

    def harian(self, since=None):
        """list of (tanggal 'YYYY-MM-DD', kelas, jumlah)."""
        w, p = self._where(since)
        with closing(self._conn()) as c:
            return c.execute(
                f"SELECT substr(s.waktu,1,10), d.kelas, COUNT(*) FROM deteksi d JOIN scan s ON s.id=d.scan_id {w} "
                "GROUP BY 1,2 ORDER BY 1", p).fetchall()

    def scan_terbaru(self, limit=20, since=None):
        w, p = self._where(since)
        with closing(self._conn()) as c:
            scans = c.execute(f"SELECT s.id, s.waktu, s.sumber, s.total FROM scan s {w} ORDER BY s.id DESC LIMIT ?", p + (limit,)).fetchall()
            out = []
            for sid, waktu, sumber, total in scans:
                cnt = dict(c.execute("SELECT kelas, COUNT(*) FROM deteksi WHERE scan_id=? GROUP BY kelas", (sid,)).fetchall())
                out.append({"id": sid, "waktu": waktu, "sumber": sumber, "total": total, **{k: cnt.get(k, 0) for k in KELAS}})
        return out

    def ekspor_csv(self, since=None):
        w, p = self._where(since)
        with closing(self._conn()) as c:
            rows = c.execute(
                f"SELECT s.id, s.waktu, s.sumber, d.kelas, d.conf FROM deteksi d JOIN scan s ON s.id=d.scan_id {w} ORDER BY s.id, d.id", p).fetchall()
        buf = io.StringIO()
        wr = csv.writer(buf)
        wr.writerow(["scan_id", "waktu", "sumber", "kelas", "confidence"])
        wr.writerows(rows)
        return buf.getvalue()
