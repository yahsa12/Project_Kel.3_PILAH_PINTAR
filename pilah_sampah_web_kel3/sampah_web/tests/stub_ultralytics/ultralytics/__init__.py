"""Stub ultralytics HANYA untuk menguji alur kode (BUKAN model asli)."""
import numpy as np


class _Boxes:
    def __init__(self, ids):
        self.xyxy = np.array([[10, 10, 120, 120], [150, 40, 260, 200], [20, 150, 100, 230], [200, 10, 290, 60]], dtype=float)
        self.conf = np.array([0.91, 0.84, 0.77, 0.66])
        self.cls = np.array([0, 1, 2, 3], dtype=float)
        self.id = np.array(ids, dtype=float) if ids is not None else None

    def __len__(self):
        return len(self.cls)


class _R:
    def __init__(self, ids=None):
        self.boxes = _Boxes(ids)


class YOLO:
    def __init__(self, path):
        self.path = str(path)
        if "rinci" in self.path:   # model dengan kelas rinci (uji peta kelas)
            self.names = {0: "food waste", 1: "Plastic-Bottle", 2: "styrofoam", 3: "battery"}
        else:
            self.names = {0: "organik", 1: "anorganik", 2: "residu", 3: "B3"}
        self.predictor = object()

    def predict(self, img, conf=0.5, verbose=False, **kwargs):
        if kwargs.get("augment") and "nota" in self.path:
            raise RuntimeError("TTA tidak didukung")            # uji fallback TTA
        return [_R()]

    def track(self, img, conf=0.5, persist=True, tracker="bytetrack.yaml", verbose=False, **kwargs):
        if "rusak" in self.path:
            raise RuntimeError("tracker tidak tersedia")            # uji fallback
        return [_R(None if "noid" in self.path else [1, 2, 3, 4])]  # id tetap antar frame
