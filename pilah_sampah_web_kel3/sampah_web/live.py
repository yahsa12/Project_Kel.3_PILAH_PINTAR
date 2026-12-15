"""Akses webcam dan penghitungan objek berbasis id pelacakan."""
import os
from collections import Counter, defaultdict


def buka_kamera(sumber):
    """sumber: '0' (webcam utama), '1' (kamera kedua), atau path file video."""
    import cv2
    sumber = str(sumber).strip()
    if sumber.isdigit():
        idx = int(sumber)
        return cv2.VideoCapture(idx, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(idx)
    return cv2.VideoCapture(sumber)


class PenghitungLive:
    """Mencatat setiap id pelacakan satu kali setelah terdeteksi minimal `stabil` frame."""

    def __init__(self, db, scan_id, stabil=4):
        self.db, self.sid, self.stabil = db, scan_id, stabil
        self.frames = Counter()
        self.kelas = defaultdict(Counter)
        self.conf = {}
        self.dicatat = set()
        self.hitung = Counter()

    def proses(self, deteksi):
        baru = []
        for d in deteksi:
            if d.id is None:
                continue
            self.frames[d.id] += 1
            self.kelas[d.id][d.kelas] += 1
            self.conf[d.id] = max(self.conf.get(d.id, 0.0), d.conf)
            if d.id not in self.dicatat and self.frames[d.id] >= self.stabil:
                k = self.kelas[d.id].most_common(1)[0][0]   # kelas yang paling sering muncul untuk id ini
                self.db.tambah_deteksi(self.sid, k, self.conf[d.id])
                self.dicatat.add(d.id)
                self.hitung[k] += 1
                baru.append(k)
        return baru
