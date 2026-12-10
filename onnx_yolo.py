"""
onnx_yolo.py - YOLO26 person / skateboard detection with ONNX Runtime (DirectML on the GPU), no PyTorch.

Stands in for ultralytics' YOLO(...).predict(...) where scan.py and autoreframe.py use it, because
Windows Smart App Control blocks PyTorch's DLLs on this PC.

The model is onnx-community/yolo26s-ONNX (an export of Ultralytics YOLO26s, COCO classes). It was exported
for a fixed 640x640 input; reshape() rewrites the few size-dependent constants (attention and head
reshapes, anchor points) so the same weights run on any input size that is a multiple of 32, which
is what ultralytics does with rect inference (e.g. a 2400x960 frame at imgsz=1920 -> 1920x768).
"""
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = HERE / "models" / "yolo26s.onnx"
STRIDES = (8, 16, 32)


def reshape(src, dst, H, W):
    """Write a copy of the 640x640 YOLO26 ONNX model that takes H x W input (multiples of 32)."""
    import onnx
    from onnx import numpy_helper as nh

    m = onnx.load(str(src))
    g = m.graph
    dims = g.input[0].type.tensor_type.shape.dim
    dims[2].dim_value, dims[3].dim_value = H, W
    del g.value_info[:]  # stale 640x640 shapes; onnxruntime infers them again
    n = {s: (H // s) * (W // s) for s in STRIDES}
    h32, w32 = H // 32, W // 32
    repl = {  # old reshape target -> new one
        (-1, 4, 128, 400): [-1, 4, 128, n[32]],
        (-1, 256, 20, 20): [-1, 256, h32, w32],
        (-1, 4, 6400): [-1, 4, n[8]], (-1, 80, 6400): [-1, 80, n[8]],
        (-1, 4, 1600): [-1, 4, n[16]], (-1, 80, 1600): [-1, 80, n[16]],
        (-1, 4, 400): [-1, 4, n[32]], (-1, 80, 400): [-1, 80, n[32]],
    }
    consts = {nd.output[0]: nd for nd in g.node if nd.op_type == "Constant"}
    inits = {i.name: i for i in g.initializer}
    targets = []
    for nd in g.node:
        if nd.op_type != "Reshape":
            continue
        name = nd.input[1]
        if name in consts:
            targets.append(consts[name].attribute[0].t)
        elif name in inits:
            targets.append(inits[name])
    patched = set()  # some reshapes share one constant: patch each tensor once
    for t in targets:
        key = tuple(nh.to_array(t).tolist())
        if id(t) not in patched and key in repl:
            t.CopyFrom(nh.from_array(np.array(repl[key], np.int64), t.name))
            patched.add(id(t))
    new = {tuple(v) for v in repl.values()}
    done = sum(tuple(nh.to_array(t).tolist()) in new for t in targets)
    if done != 12:
        raise RuntimeError(f"expected 12 reshapes to patch, patched {done}")
    # anchor points (grid cell centres, in cells) and the stride of each
    ax, ay, st = [], [], []
    for s in STRIDES:
        yy, xx = np.meshgrid(np.arange(H // s) + 0.5, np.arange(W // s) + 0.5, indexing="ij")
        ax.append(xx.ravel()), ay.append(yy.ravel()), st.append(np.full(xx.size, s))
    anchors = np.stack([np.concatenate(ax), np.concatenate(ay)])[None].astype(np.float32)
    strides = np.concatenate(st)[None].astype(np.float32)
    for name, arr in (("/model.23/Unsqueeze_15_output_0", anchors), ("/model.23/Transpose_1_output_0", strides)):
        old = nh.to_array(inits[name])
        if old.shape[-1] != 8400:
            raise RuntimeError(f"unexpected shape for {name}: {old.shape}")
        inits[name].CopyFrom(nh.from_array(arr.astype(old.dtype), name))  # fp16 models keep fp16
    # boxes were divided by 640 to make them relative; keep them in input pixels instead
    for nd in g.node:
        if nd.name == "/model.23/Div_3":
            name = nd.input[1]
            t = consts[name].attribute[0].t if name in consts else inits[name]
            old = nh.to_array(t)
            if float(old) != 640.0:
                raise RuntimeError("unexpected box scale")
            t.CopyFrom(nh.from_array(np.array(1.0, old.dtype), t.name))
    onnx.save(m, str(dst))


class _Arr:
    def __init__(self, a):
        self.a = a

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Boxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = _Arr(xyxy), _Arr(conf), _Arr(cls)


class _Result:
    def __init__(self, boxes):
        self.boxes = boxes


def fastest_gpu(ort):
    """DirectML adapter index of the fastest GPU. Index 0 on this laptop is the Intel iGPU, which is
    ~25x slower than the RTX and resets ("GPU device instance has been suspended") under long loads.
    Set YOLO_DML_DEVICE to force one."""
    import json
    import os
    import time
    if os.environ.get("YOLO_DML_DEVICE"):
        return int(os.environ["YOLO_DML_DEVICE"])
    cache = HERE / "models" / "dml_device.json"
    if cache.exists():
        return json.load(open(cache))["device_id"]
    so = ort.SessionOptions()
    so.log_severity_level = 3
    x = np.zeros((1, 3, 640, 640), np.float32)
    best, best_t = 0, 1e9
    for dev in range(4):
        try:
            s = ort.InferenceSession(str(MODEL), so, providers=[("DmlExecutionProvider", {"device_id": dev})])
            if "DmlExecutionProvider" not in s.get_providers():
                continue
            s.run(None, {"pixel_values": x})
            t = time.time()
            for _ in range(3):
                s.run(None, {"pixel_values": x})
            t = time.time() - t
        except Exception:
            continue
        if t < best_t:
            best, best_t = dev, t
    json.dump({"device_id": best}, open(cache, "w"))
    return best


class OnnxYolo:
    def __init__(self, path=MODEL):
        import onnxruntime as ort
        self.ort, self.path, self.sessions = ort, Path(path), {}
        self.device = fastest_gpu(ort)

    def _session(self, H, W):
        if (H, W) not in self.sessions:
            p = self.path.with_name(f"{self.path.stem}_{H}x{W}.onnx")
            if not p.exists():
                reshape(self.path, p, H, W)
            so = self.ort.SessionOptions()
            so.log_severity_level = 3
            self.sessions[(H, W)] = self.ort.InferenceSession(
                str(p), so, providers=[("DmlExecutionProvider", {"device_id": self.device}), "CPUExecutionProvider"])
        return self.sessions[(H, W)]

    def predict(self, imgs, classes=None, conf=0.25, imgsz=640, verbose=False):
        """BGR uint8 image(s) -> list of results with .boxes.xyxy / .conf / .cls in image pixels
        (same as ultralytics with rect letterboxing: longest side -> imgsz, padded to a multiple of 32)."""
        if isinstance(imgs, np.ndarray):
            imgs = [imgs]
        h0, w0 = imgs[0].shape[:2]
        r = min(imgsz / h0, imgsz / w0)
        nw, nh_ = int(round(w0 * r)), int(round(h0 * r))
        W, H = -(-nw // 32) * 32, -(-nh_ // 32) * 32
        dx, dy = (W - nw) / 2, (H - nh_) / 2
        top, left = int(round(dy - 0.1)), int(round(dx - 0.1))
        batch = np.empty((len(imgs), 3, H, W), np.float32)
        for i, im in enumerate(imgs):
            if im.shape[:2] != (h0, w0):
                raise ValueError("all images in a batch must have the same size")
            x = cv2.resize(im, (nw, nh_), interpolation=cv2.INTER_LINEAR) if (nw, nh_) != (w0, h0) else im
            if (W, H) != (nw, nh_):
                x = cv2.copyMakeBorder(x, top, H - nh_ - top, left, W - nw - left, cv2.BORDER_CONSTANT,
                                       value=(114, 114, 114))
            batch[i] = x[:, :, ::-1].transpose(2, 0, 1) / np.float32(255)
        logits, boxes = self._session(H, W).run(None, {"pixel_values": batch})
        out = []
        for lg, bx in zip(logits, boxes):
            k = lg.argmax(1)
            s = 1 / (1 + np.exp(-lg[np.arange(len(k)), k]))
            keep = s >= conf
            if classes is not None:
                keep &= np.isin(k, classes)
            cx, cy, bw, bh = bx[keep].T
            xyxy = np.stack([cx - bw / 2 - left, cy - bh / 2 - top, cx + bw / 2 - left, cy + bh / 2 - top], 1) / r
            xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w0)
            xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h0)
            sc, kk = s[keep], k[keep]
            # the one-to-one head is meant to need no NMS, but at low confidence it can still give two
            # boxes for one person; ultralytics' YOLO11 (which the trick model was tuned on) ran NMS at 0.7
            sel = nms(xyxy, sc, kk, 0.7)
            out.append(_Result(_Boxes(xyxy[sel].astype(np.float32), sc[sel].astype(np.float32),
                                      kk[sel].astype(np.float32))))
        return out


def nms(xyxy, scores, cls, iou):
    """Indices kept by class-wise non-maximum suppression, best first."""
    keep = []
    for i in np.argsort(-scores):
        ok = True
        for j in keep:
            if cls[j] != cls[i]:
                continue
            ix = max(0.0, min(xyxy[i, 2], xyxy[j, 2]) - max(xyxy[i, 0], xyxy[j, 0]))
            iy = max(0.0, min(xyxy[i, 3], xyxy[j, 3]) - max(xyxy[i, 1], xyxy[j, 1]))
            inter = ix * iy
            a = (xyxy[i, 2] - xyxy[i, 0]) * (xyxy[i, 3] - xyxy[i, 1])
            b = (xyxy[j, 2] - xyxy[j, 0]) * (xyxy[j, 3] - xyxy[j, 1])
            if inter / max(a + b - inter, 1e-6) > iou:
                ok = False
                break
        if ok:
            keep.append(i)
    return np.array(keep, int)
