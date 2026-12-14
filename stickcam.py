"""Reframe hand-held (selfie-stick) GoPro MAX .360 clips into flat 16:9 video, on the GPU.

- Leveling: the camera orientation of every frame comes from the clip's GPMF metadata (CORI quaternions,
  GRAV gravity vectors), so the horizon stays level however the stick swings.
- Aim: the stick sits on the camera's tripod screw, so the camera's -y axis always points at the hand holding
  it. The view follows that direction, turned a fixed amount towards the body, smoothed.
- Projection: general perspective (eye d behind the sphere centre: d=0 rectilinear, d=1 stereographic), which
  keeps a rider who is a metre from the lens in frame without the stretching of a flat wide angle.
- Rendering: one ONNX graph on DirectML samples the decoder's NV12 planes directly, converts full range to
  video range and hands NV12 to the h264_qsv encoder, so the CPU only moves bytes.

    python stickcam.py <edit.json>                       renders every output of an edit list, then joins "final"
    python stickcam.py <edit.json> <output name> ...     renders just these outputs
    python stickcam.py <edit.json> --join                only joins the rendered outputs into "final"

Edit list (JSON, paths relative to it):
    {"folder": ".", "out": ".", "prefix": "Viikko 51 ", "quality": 24,
     "outputs": {"slams": [{"clip": "GS017112.360", "start": 8.6, "end": 15.8}, ...],
                 "outro": {"segments": [...], "subs": "tekstitykset/outro_fi.srt"}},
     "final": {"name": "slams + outro", "parts": ["slams", "outro"]}}
A segment is "stick" view unless it says otherwise (see segment_views). For a camera left standing in the snow,
    {"clip": ..., "start": ..., "end": ..., "view": "planted", "follow": true}
pans and zooms with the rider, who is found by what moves against the still background. Subtitle times count from the start of
that output, and the cues are burned into the picture: edit the .srt and render that output and --join again.
"""
import json
import math
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import autoreframe as ar  # noqa: E402
import gpmf  # noqa: E402

FPS_STR = "60000/1001"
FPS = 60000 / 1001
OUT_W, OUT_H = 1920, 1080
M = np.diag([1.0, -1.0, 1.0])  # GPMF camera axes (x right, y down, z front) -> autoreframe axes (y up)


# ---------------------------------------------------------------------------------------------- orientation
def qmats(q):
    """(n, 4) quaternions (w, x, y, z) -> (n, 3, 3) rotation matrices."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def align(a, b):
    """Rotation taking unit vector a onto unit vector b (minimal rotation)."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.999999:
        p = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
        v = np.cross(a, p)
        v /= np.linalg.norm(v)
        return 2 * np.outer(v, v) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def smooth_rows(a, sigma):
    """Gaussian smoothing of each column of a (n, k) array over n, sigma in samples."""
    if sigma <= 0 or len(a) < 2:
        return a
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return np.stack([np.convolve(np.pad(a[:, j], r, mode="edge"), k, mode="valid") for j in range(a.shape[1])], 1)


def n_frames(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=nb_read_packets", "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout
    return int(out.strip().split(",")[0])


def orientation(path):
    """(n_frames, 3, 3) world->camera matrices (autoreframe axes; world = leveled, heading of the first frame's
    camera). Cached next to the clip in .stickcam/<clip>.ori.npy."""
    path = Path(path)
    cache = path.parent / ".stickcam" / f"{path.stem}.ori.npy"
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        return np.load(cache)
    nf = n_frames(path)
    pl = gpmf.payloads(path)
    _, grav = gpmf.series(pl, "GRAV")
    _, cori = gpmf.series(pl, "CORI")
    C = qmats(cori).transpose(0, 2, 1)  # gpmf camera -> W0 (the camera's own start frame, gpmf axes)
    g = grav / np.linalg.norm(grav, axis=1, keepdims=True)
    gw = smooth_rows(np.einsum("nij,nj->ni", C, g), 2.0 * FPS)  # gravity in W0: constant up to slow drift
    k = len(C)
    idx = np.clip(np.round(np.arange(nf) * (k / nf)).astype(int), 0, k - 1) if abs(k - nf) > 2 \
        else np.clip(np.arange(nf), 0, k - 1)
    w2c = np.empty((nf, 3, 3), np.float32)
    for i, j in enumerate(idx):
        L = align(M @ gw[j], np.array([0, -1.0, 0]))  # W0 (our axes) -> leveled world
        w2c[i] = M @ C[j].T @ M @ L.T
    cache.parent.mkdir(exist_ok=True)
    np.save(cache, w2c)
    return w2c


# ---------------------------------------------------------------------------------------------- camera path
def look_at(t):
    """(n, 3) unit view directions -> (n, 3, 3) view->world matrices with a level horizon."""
    t = t / np.linalg.norm(t, axis=1, keepdims=True)
    up = np.array([0, 1.0, 0])
    right = np.cross(up, t)
    nr = np.linalg.norm(right, axis=1, keepdims=True)
    right = np.where(nr > 1e-6, right / np.maximum(nr, 1e-9), np.array([1.0, 0, 0]))
    up2 = np.cross(t, right)
    return np.stack([right, up2, t], axis=2)


def direction(yaw_deg, pitch_deg):
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    return np.stack([np.cos(p) * np.sin(y), np.sin(p), np.cos(p) * np.cos(y)], -1)


def yaw_pitch(v):
    return np.degrees(np.arctan2(v[..., 0], v[..., 2])), np.degrees(np.arcsin(np.clip(v[..., 1], -1, 1)))


def stick_path(w2c, yaw_off=-35.0, pitch_gain=0.45, pitch_bias=-7.0, pitch_min=-35.0, pitch_max=12.0,
               smooth_s=0.35):
    """View->world matrices that keep the rider holding the stick in frame.
    The stick (camera -y) points at the rider's hand; the body is yaw_off degrees beside it and lower down
    the higher the camera is held (pitch = pitch_gain * hand pitch + pitch_bias). The defaults fit riding with
    the stick held out to the side; for talking into a camera held at chest height use e.g. yaw_off=18,
    pitch_gain=0, pitch_bias=40, pitch_min=-90, pitch_max=90."""
    s = -w2c[:, 1, :].astype(np.float64)  # camera -y axis in world coordinates
    s = smooth_rows(s, 0.15 * FPS)
    yaw, pitch = yaw_pitch(s / np.linalg.norm(s, axis=1, keepdims=True))
    tgt = direction(yaw + yaw_off, np.clip(pitch_gain * pitch + pitch_bias, pitch_min, pitch_max))
    tgt = smooth_rows(tgt, smooth_s * FPS)
    return look_at(tgt)


def fixed_path(n, yaw, pitch):
    return look_at(np.repeat(direction(yaw, pitch)[None], n, 0))


def scale_for(hfov, d, width=OUT_W):
    """Tangent-plane units per output pixel for horizontal field of view hfov (degrees) and eye distance d."""
    th = math.radians(hfov / 2)
    return (1 + d) * math.sin(th) / (math.cos(th) + d) / (width / 2)


# ---------------------------------------------------------------------------------------------- GPU renderer
def build_model(path, raw_w, face, ow, oh, out="nv12"):
    """ONNX graph: raw stacked NV12 frame of both .360 streams (y: [2f, raw_w] uint8, uv: [f, raw_w/2, 2] uint8),
    A (3x3: view ray -> camera ray), p = (scale, d) -> yo [oh, ow] + uvo [oh/2, ow/2, 2] video-range NV12,
    or (out="bgr") bgr [oh, ow, 3] uint8."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    f = face
    cut = f // 2 - 16
    o1, o2 = cut, raw_w - cut - 64
    H = 2 * f
    nodes, inits, cnt = [], [], [0]

    def c(val, dtype=np.float32):
        cnt[0] += 1
        name = f"c{cnt[0]}"
        inits.append(numpy_helper.from_array(np.asarray(val, dtype), name))
        return name

    def n(op, *ins, out=None, **kw):
        cnt[0] += 1
        o = out or f"t{cnt[0]}"
        nodes.append(helper.make_node(op, list(ins), [o], **kw))
        return o

    def sl(x, a, b, axis):
        return n("Slice", x, c([a], np.int64), c([b], np.int64), c([axis], np.int64))

    one, two, three, zero = c([1.0]), c([2.0]), c([3.0]), c([0.0])

    def fix(x, axis, sub):
        """Blend the two 64 px lens-overlap strips down to 32 px (like GoProMaxSource._fix); sub = 2 for chroma."""
        k, p1, p2, w = 32 // sub, o1 // sub, o2 // sub, raw_w // sub
        shape = [1] * (axis + 1)
        shape[axis] = k
        ramp = (np.arange(k, dtype=np.float32) + 0.5) / k
        r, r1 = c(ramp.reshape(shape)), c((1 - ramp).reshape(shape))

        def blend(p):
            return n("Add", n("Mul", sl(x, p, p + k, axis), r1), n("Mul", sl(x, p + k, p + 2 * k, axis), r))
        return n("Concat", sl(x, 0, p1, axis), blend(p1), sl(x, p1 + 2 * k, p2, axis), blend(p2),
                 sl(x, p2 + 2 * k, w, axis), axis=axis)

    s, d = sl("p", 0, 1, 0), sl("p", 1, 2, 0)
    onepd = n("Add", one, d)

    def grid(gw, gh, step):
        """GridSample grid for an output raster of gw x gh pixels, each `step` output pixels wide."""
        U = ((np.arange(gw) + 0.5) * step - ow / 2).reshape(1, gw)
        V = ((np.arange(gh) + 0.5) * step - oh / 2).reshape(gh, 1)
        u, v = n("Mul", c(U), s), n("Mul", c(V), s)
        r = n("Sqrt", n("Add", n("Mul", u, u), n("Mul", v, v)))
        a = n("Div", r, onepd)
        th = n("Add", n("Atan", a), n("Asin", n("Div", n("Mul", a, d), n("Sqrt", n("Add", n("Mul", a, a), one)))))
        k = n("Div", n("Sin", th), n("Max", r, c([1e-12])))
        flat = c([1, -1], np.int64)
        x = n("Reshape", n("Mul", u, k), flat)
        y = n("Reshape", n("Mul", n("Neg", v), k), flat)
        z = n("Reshape", n("Cos", th), flat)
        C = n("MatMul", "A", n("Concat", x, y, z, axis=0))  # camera rays [3, N]
        cx, cy, cz = (sl(C, i, i + 1, 0) for i in range(3))
        ax, ay, az = n("Abs", cx), n("Abs", cy), n("Abs", cz)
        xm = n("And", n("GreaterOrEqual", ax, ay), n("GreaterOrEqual", ax, az))
        ym = n("And", n("GreaterOrEqual", ay, ax), n("GreaterOrEqual", ay, az))
        zp = n("Greater", cz, zero)
        m = n("Max", n("Max", ax, ay), az)
        sx, sy = n("Sign", cx), n("Sign", cy)
        # faces as in GoProMaxSource.maps: front/right/left on row 0, down/back/up (rotated) on row 1
        nu = n("Where", xm, n("Neg", n("Mul", sx, cz)), n("Where", ym, n("Mul", sy, cz), n("Where", zp, cx, cy)))
        nv = n("Where", xm, n("Neg", cy), n("Where", ym, n("Neg", cx), n("Where", zp, n("Neg", cy), n("Neg", cx))))
        col = n("Where", xm, n("Add", one, sx), n("Where", ym, n("Add", one, sy), one))
        row = n("Where", xm, zero, n("Where", ym, one, n("Where", zp, zero, one)))
        k4 = c([4 / math.pi])
        eu = n("Mul", k4, n("Atan", n("Div", nu, m)))
        ev = n("Mul", k4, n("Atan", n("Div", nv, m)))
        ev = n("Min", n("Max", ev, c([-1 + 1.0 / f])), c([1 - 1.0 / f]))  # stay inside the face row
        gx = n("Sub", n("Div", n("Add", n("Add", n("Mul", two, col), eu), one), three), one)
        gy = n("Add", row, n("Div", n("Sub", ev, one), two))
        g = n("Concat", n("Transpose", gx, perm=[1, 0]), n("Transpose", gy, perm=[1, 0]), axis=1)
        return n("Reshape", g, c([1, gh, gw, 2], np.int64))

    Y = n("Reshape", fix(n("Cast", "y", to=TensorProto.FLOAT), 1, 1), c([1, 1, H, 3 * f], np.int64))
    UV = n("Unsqueeze", fix(n("Transpose", n("Cast", "uv", to=TensorProto.FLOAT), perm=[2, 0, 1]), 2, 2),
           c([0], np.int64))
    gl = grid(ow, oh, 1)
    ys = n("GridSample", Y, gl, mode="bilinear", padding_mode="border", align_corners=0)
    if out == "nv12":
        ys = n("Floor", n("Add", n("Mul", ys, c([219 / 255])), c([16.5])))
        n("Cast", n("Reshape", ys, c([oh, ow], np.int64)), to=TensorProto.UINT8, out="yo")
        uvs = n("GridSample", UV, grid(ow // 2, oh // 2, 2), mode="bilinear", padding_mode="border",
                align_corners=0)
        uvs = n("Floor", n("Add", n("Mul", n("Sub", uvs, c([128.0])), c([224 / 255])), c([128.5])))
        uvs = n("Transpose", n("Reshape", uvs, c([2, oh // 2, ow // 2], np.int64)), perm=[1, 2, 0])
        n("Cast", uvs, to=TensorProto.UINT8, out="uvo")
        outputs = [helper.make_tensor_value_info("yo", TensorProto.UINT8, [oh, ow]),
                   helper.make_tensor_value_info("uvo", TensorProto.UINT8, [oh // 2, ow // 2, 2])]
    else:  # full-range BT.709 YUV -> BGR at full resolution (analysis views)
        uvs = n("GridSample", UV, gl, mode="bilinear", padding_mode="border", align_corners=0)
        uvs = n("Sub", n("Reshape", uvs, c([2, oh, ow], np.int64)), c([128.0]))
        U_, V_ = sl(uvs, 0, 1, 0), sl(uvs, 1, 2, 0)
        Yp = n("Reshape", ys, c([1, oh, ow], np.int64))
        B = n("Add", Yp, n("Mul", U_, c([1.8556])))
        G = n("Sub", n("Sub", Yp, n("Mul", U_, c([0.1873]))), n("Mul", V_, c([0.4681])))
        R = n("Add", Yp, n("Mul", V_, c([1.5748])))
        bgr = n("Min", n("Max", n("Concat", B, G, R, axis=0), c([0.0])), c([255.0]))
        bgr = n("Transpose", n("Floor", n("Add", bgr, c([0.5]))), perm=[1, 2, 0])
        n("Cast", bgr, to=TensorProto.UINT8, out="bgr")
        outputs = [helper.make_tensor_value_info("bgr", TensorProto.UINT8, [oh, ow, 3])]
    inputs = [helper.make_tensor_value_info("y", TensorProto.UINT8, [H, raw_w]),
              helper.make_tensor_value_info("uv", TensorProto.UINT8, [H // 2, raw_w // 2, 2]),
              helper.make_tensor_value_info("A", TensorProto.FLOAT, [3, 3]),
              helper.make_tensor_value_info("p", TensorProto.FLOAT, [2])]
    model = helper.make_model(helper.make_graph(nodes, "stickcam", inputs, outputs, inits),
                              opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


class Renderer:
    """Reframes raw .360 NV12 frames on the GPU (DirectML), output NV12 (video range) or BGR."""

    def __init__(self, raw_w, face, ow=OUT_W, oh=OUT_H, out="nv12"):
        import onnxruntime as ort
        from onnx_yolo import fastest_gpu
        self.raw_w, self.face, self.ow, self.oh, self.out = raw_w, face, ow, oh, out
        p = HERE / "models" / f"stickcam_{raw_w}x{face}_{ow}x{oh}_{out}.onnx"
        if not p.exists() or p.stat().st_mtime < Path(__file__).stat().st_mtime:
            p.parent.mkdir(exist_ok=True)
            build_model(p, raw_w, face, ow, oh, out)
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(p), so, providers=[
            ("DmlExecutionProvider", {"device_id": fastest_gpu(ort)}), "CPUExecutionProvider"])

    def __call__(self, frame, A, scale, d):
        y, uv = frame
        res = self.sess.run(None, {"y": y, "uv": uv, "A": np.asarray(A, np.float32),
                                   "p": np.array([scale, d], np.float32)})
        return res if self.out == "nv12" else res[0]


def frames(path, raw_w, face, start_frame, count):
    """Raw NV12 frames (y [2f, raw_w], uv [f, raw_w/2, 2]) of both .360 video streams, decoded on the GPU,
    starting at frame start_frame. Read ahead on a thread."""
    H = 2 * face
    ny, nuv = raw_w * H, raw_w * H // 2
    cmd = ["ffmpeg", "-v", "error", "-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
    if start_frame > 0:
        cmd += ["-ss", f"{(start_frame - 0.5) / FPS:.6f}"]
    cmd += ["-i", str(path), "-filter_complex",
            "[0:v:0]hwdownload,format=nv12[a];[0:v:1]hwdownload,format=nv12[b];[a][b]vstack[v]",
            "-map", "[v]", "-frames:v", str(count), "-f", "rawvideo", "-pix_fmt", "nv12", "-"]
    q = queue.Queue(maxsize=6)

    def reader():
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=(ny + nuv) * 2)
        try:
            while True:
                buf = proc.stdout.read(ny + nuv)
                if len(buf) < ny + nuv:
                    break
                a = np.frombuffer(buf, np.uint8)
                q.put((a[:ny].reshape(H, raw_w), a[ny:].reshape(H // 2, raw_w // 2, 2)))
        finally:
            q.put(None)
            proc.stdout.close()
            proc.kill()
            proc.wait()

    threading.Thread(target=reader, daemon=True).start()
    while True:
        item = q.get()
        if item is None:
            return
        yield item


class Encoder:
    """h264 (Intel Quick Sync) 1080p59.94 + AAC from the source clips' audio, in the order of the segments.
    segments: [(clip path, start s, duration s)]; video NV12 frames are written in the same order."""

    def __init__(self, out, segments, quality=24, ow=OUT_W, oh=OUT_H, codec="h264_qsv"):
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "nv12", "-s", f"{ow}x{oh}",
               "-framerate", FPS_STR, "-i", "-"]
        fc = []
        for i, (clip, t, dur) in enumerate(segments):
            cmd += ["-ss", f"{t:.6f}", "-t", f"{dur:.6f}", "-i", str(clip)]
            fade = min(0.03, dur / 4)
            fc.append(f"[{i + 1}:a:0]aresample=48000,apad,atrim=duration={dur:.6f},"
                      f"afade=t=in:d={fade:.3f},afade=t=out:st={dur - fade:.6f}:d={fade:.3f}[a{i}]")
        fc.append("".join(f"[a{i}]" for i in range(len(segments))) + f"concat=n={len(segments)}:v=0:a=1[aout]")
        cmd += ["-filter_complex", ";".join(fc), "-map", "0:v", "-map", "[aout]"]
        if codec == "h264_qsv":
            cmd += ["-c:v", "h264_qsv", "-preset", "veryslow", "-global_quality", str(quality)]
        else:
            cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(quality)]
        cmd += ["-g", "120", "-pix_fmt", "nv12" if codec == "h264_qsv" else "yuv420p",
                "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.q = queue.Queue(maxsize=8)
        self.t = threading.Thread(target=self._writer, daemon=True)
        self.t.start()

    def _writer(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            for plane in item:
                self.proc.stdin.write(plane.tobytes())

    def write(self, yo, uvo):
        self.q.put((yo, uvo))

    def close(self):
        self.q.put(None)
        self.t.join()
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("encoder failed")


# ---------------------------------------------------------------------------------------------- subtitles
class Subtitles:
    """Cues of an .srt burned into NV12 frames (times in seconds of the output video). The text is drawn by
    burn_subs.py (white, black outline, bottom centre), so it looks like the subtitles made with that tool."""

    def __init__(self, srt, ow=OUT_W, oh=OUT_H):
        import tempfile

        from PIL import Image

        import burn_subs
        self.cues = []
        with tempfile.TemporaryDirectory() as tmp:
            for n, (a, b, text) in enumerate(burn_subs.parse_srt(srt)):
                png = Path(tmp) / f"{n}.png"
                burn_subs.render_cue(text, ow, oh, png)
                rgba = np.asarray(Image.open(png).convert("RGBA"), np.float32) / 255
                ys, xs = np.nonzero(rgba[..., 3] > 0)
                if not len(ys):
                    continue
                y0, x0 = ys.min() // 2 * 2, xs.min() // 2 * 2
                y1, x1 = min(oh, (ys.max() // 2 + 1) * 2), min(ow, (xs.max() // 2 + 1) * 2)
                c = rgba[y0:y1, x0:x1]
                al = c[..., 3]
                yf = 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]  # BT.709, video range
                Y = 16 + 219 * yf
                U = 128 + 224 * (c[..., 2] - yf) / 1.8556
                V = 128 + 224 * (c[..., 0] - yf) / 1.5748
                h2, w2 = (y1 - y0) // 2, (x1 - x0) // 2

                def half(x):
                    return x.reshape(h2, 2, w2, 2).mean((1, 3))
                uv = np.stack([half(U * al), half(V * al)], -1)
                self.cues.append((a, b, y0, x0, Y * al, al, uv, half(al)[..., None]))

    def apply(self, t, yo, uvo):
        for a, b, y0, x0, ypm, al, uvpm, al2 in self.cues:
            if a <= t < b:
                h, w = al.shape
                r = yo[y0:y0 + h, x0:x0 + w].astype(np.float32)
                yo[y0:y0 + h, x0:x0 + w] = np.clip(r * (1 - al) + ypm + 0.5, 0, 255).astype(np.uint8)
                r = uvo[y0 // 2:y0 // 2 + h // 2, x0 // 2:x0 // 2 + w // 2].astype(np.float32)
                uvo[y0 // 2:y0 // 2 + h // 2, x0 // 2:x0 // 2 + w // 2] = \
                    np.clip(r * (1 - al2) + uvpm + 0.5, 0, 255).astype(np.uint8)
        return yo, uvo


# ---------------------------------------------------------------------------------------------- edit lists
STICK_HFOV, STICK_D = 165.0, 1.0  # stick view: wide enough for head and board, stereographic


def segment_frames(seg):
    a = round(seg["start"] * FPS)
    b = round(seg["end"] * FPS)
    return a, b


def segment_views(seg, w2c):
    """Per frame of a segment: A (view ray -> camera ray, [n, 3, 3]), scale [n] and d [n].
    view "stick" (default): follow the rider holding the stick (seg "stick": stick_path arguments, "hfov", "d");
    "fixed": a fixed world direction ("yaw", "pitch", "hfov", "d"); "planted": see planted_views."""
    a, b = segment_frames(seg)
    mode = seg.get("view", "stick")
    if mode == "planted":
        return planted_views(seg, w2c, a, b)
    W = w2c[np.minimum(np.arange(a, b), len(w2c) - 1)].astype(np.float64)
    if mode == "stick":
        Rv = stick_path(W, **seg.get("stick", {}))
    elif mode == "fixed":
        Rv = fixed_path(len(W), seg.get("yaw", 0.0), seg.get("pitch", 0.0))
    else:
        raise ValueError(f"unknown view mode {mode}")
    d = seg.get("d", STICK_D)
    return W @ Rv, np.full(len(W), scale_for(seg.get("hfov", STICK_HFOV), d)), np.full(len(W), d)


def planted_views(seg, w2c, a, b):
    """Views for a camera left standing on its stick while the rider walks around it ("view": "planted").
    "keys": [[t, yaw, pitch, hfov, d], ...] with t in clip seconds; the view eases from key to key (yaw may run
    past 180 to stay continuous). Directions are in the leveled world of the camera's orientation at "tref":
    the camera does not move, so that one orientation serves every frame (CORI's heading drifts by about
    0.08 deg/s even on a still camera, which would slowly turn the view).
    "follow": true (or {"until": t}) instead of "keys": the keys come from tracking the rider (with_follow).
    "pickup": [t, blend] - at t (the camera must still be standing) the per-frame orientation takes over and
    the view blends from the keyed one into the stick view ("stick", "hfov", "d" as in stick mode) over blend
    seconds."""
    n = b - a
    t = np.arange(a, b) / FPS
    keys = np.asarray(seg["keys"], float)
    sm = seg.get("smooth", 0.5) * FPS

    def ease(col, log=False):
        v = np.log(keys[:, col]) if log else keys[:, col]
        v = smooth_rows(np.interp(t, keys[:, 0], v)[:, None], sm)[:, 0]
        return np.exp(v) if log else v
    yaw, pitch, hfov, d = ease(1), ease(2), ease(3, log=True), ease(4)
    Wref = w2c[min(round(seg["tref"] * FPS), len(w2c) - 1)].astype(np.float64)
    f = direction(yaw, pitch)
    A = Wref @ look_at(f)
    if "pickup" in seg:
        tp, blend = seg["pickup"]
        k0 = int(np.searchsorted(t, tp))
        if k0 < n:
            W = w2c[np.minimum(np.arange(a + k0, b), len(w2c) - 1)].astype(np.float64)
            D = W[0].T @ Wref  # tref world -> world of frame k0: the heading drift so far
            fp = f[k0:] @ D.T
            fs = stick_path(W, **seg.get("stick", {}))[:, :, 2]
            u = np.clip((t[k0:] - tp) / max(blend, 1e-6), 0, 1)
            u = (u * u * (3 - 2 * u))[:, None]
            fb = (1 - u) * fp + u * fs
            A[k0:] = W @ look_at(fb / np.linalg.norm(fb, axis=1, keepdims=True))
            u = u[:, 0]
            hfov[k0:] = np.exp((1 - u) * np.log(hfov[k0:]) + u * np.log(seg.get("hfov", STICK_HFOV)))
            d[k0:] = (1 - u) * d[k0:] + u * seg.get("d", STICK_D)
    return A, np.array([scale_for(h, x) for h, x in zip(hfov, d)]), d


# ---------------------------------------------------------------------------------------------- following
def track_rider(clip, src, w2c, t0, t1, tref, pad=4.0, step=6, thresh=28):
    """Find the rider around a standing camera: [(t, yaw, pitch, height)] of the biggest moving blob, sampled
    every step frames over t0..t1. A ring of 8 low-res views at the horizon (in the leveled world at tref) is
    compared with its median over t0-pad..t1+pad; the camera stands still, so what differs is what moves.
    Cached next to the clip in .stickcam/<clip>.track_<t0>_<t1>.npy."""
    import cv2
    clip = Path(clip)
    cache = clip.parent / ".stickcam" / f"{clip.stem}.track_{t0:.2f}_{t1:.2f}.npy"
    if cache.exists() and cache.stat().st_mtime >= clip.stat().st_mtime:
        return np.load(cache)
    a, b = max(0, int((t0 - pad) * FPS)), min(len(w2c) - 2, int((t1 + pad) * FPS))
    Wref = w2c[min(round(tref * FPS), len(w2c) - 1)].astype(np.float64)
    vw, nv = 96, 8
    hf = 360 / nv
    f = (vw / 2) / math.tan(math.radians(hf / 2))
    rend = Renderer(src.raw_w, src.face, vw, vw, out="bgr")
    views = [Wref @ fixed_path(1, k * hf, 0.0)[0] for k in range(nv)]
    scale = scale_for(hf, 0.0, vw)
    pans, ts = [], []
    for i, fr in enumerate(frames(clip, src.raw_w, src.face, a, b - a)):
        if i % step == 0:
            pans.append(np.hstack([cv2.cvtColor(np.ascontiguousarray(rend(fr, A, scale, 0.0)), cv2.COLOR_BGR2GRAY)
                                   for A in views]).astype(np.float32))
            ts.append((a + i) / FPS)
    pans = np.stack(pans)
    bg = np.median(pans, 0)
    xs = np.arange(vw * nv)
    colyaw = (xs // vw) * hf + np.degrees(np.arctan(((xs % vw) - (vw - 1) / 2) / f))
    rowpitch = -np.degrees(np.arctan((np.arange(vw) - (vw - 1) / 2) / f))
    out = []
    for t, p in zip(ts, pans):
        if not t0 - 0.5 <= t <= t1 + 0.5:
            continue
        m = cv2.morphologyEx((np.abs(p - bg) > thresh).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        col = m.sum(0).astype(np.float32)
        if col.sum() < 15:
            continue
        x = int(np.convolve(np.r_[col, col[:24]], np.ones(25), "same")[:len(col)].argmax())
        ys = np.nonzero(m[:, (np.arange(x - 30, x + 31) % len(col))].sum(1))[0]
        if len(ys):
            out.append((t, colyaw[x], rowpitch[ys].mean(), rowpitch[ys.min()] - rowpitch[ys.max()]))
    out = np.array(out, np.float64).reshape(-1, 4)
    cache.parent.mkdir(exist_ok=True)
    np.save(cache, out)
    return out


def follow_keys(track, start, end, until=None, hfov=(75.0, 150.0)):
    """Planted-view keys that follow a track_rider track: aim at the rider, zoom to about 3x the rider's height
    (wider and more stereographic as the rider comes close). After "until" the view holds where it was."""
    t = track[:, 0]
    yaw = np.degrees(np.unwrap(np.radians(track[:, 1])))
    cols = [yaw, track[:, 2], track[:, 3]]
    med = lambda v: np.array([np.median(np.pad(v, 2, mode="edge")[i:i + 5]) for i in range(len(v))])
    yaw, pitch, height = (smooth_rows(med(v)[:, None], s)[:, 0] for v, s in zip(cols, (1.0, 2.0, 2.0)))
    hf = np.clip(3.2 * height, *hfov)
    d = 0.3 + 0.7 * (hf - hfov[0]) / (hfov[1] - hfov[0])
    keys = []
    for tk in np.arange(start, end + 1e-6, 0.2):
        tq = min(tk, until) if until is not None else tk
        keys.append([round(float(tk), 2), float(np.interp(tq, t, yaw)), float(np.clip(np.interp(tq, t, pitch), -20, 15)),
                     float(np.interp(tq, t, hf)), float(np.interp(tq, t, d))])
    return keys


def with_follow(seg, clip, src, w2c, log=print):
    """A planted segment with "follow" gets its keys from tracking the rider (see track_rider, follow_keys):
    "follow": true, or {"until": t} to hold the view after t (when the tracker would wander off)."""
    if seg.get("view") != "planted" or not seg.get("follow"):
        return seg
    seg = dict(seg)
    seg.setdefault("tref", round((seg["start"] + seg["end"]) / 2, 2))
    seg.setdefault("smooth", 0.3)
    track = track_rider(clip, src, w2c, seg["start"], seg["end"], seg["tref"])
    if len(track) < 3:
        log(f"  {Path(clip).name}: rider not found, keeping a fixed view")
        seg.setdefault("keys", [[seg["start"], 0, -5, 150, 1.0]])
        return seg
    fo = seg["follow"] if isinstance(seg["follow"], dict) else {}
    seg["keys"] = follow_keys(track, seg["start"], seg["end"], fo.get("until"))
    return seg


def render(out, segs, folder, quality=24, log=print, subs=None):
    """Render segments [{clip, start, end, view...}] of clips in folder into one video file, burning in the
    subtitles of the .srt subs (times in seconds of this video) if given."""
    folder = Path(folder)
    srcs = {}
    plan = []
    for seg in segs:
        clip = folder / seg["clip"]
        if clip not in srcs:
            srcs[clip] = (ar.open_source(clip), orientation(clip))
        a, b = segment_frames(seg)
        # track before the encoder opens: an encoder left idle that long stalls the pipeline
        plan.append((clip, with_follow(seg, clip, *srcs[clip], log), a, b))
    sub = Subtitles(subs) if subs else None
    enc = Encoder(out, [(clip, a / FPS, (b - a) / FPS) for clip, seg, a, b in plan], quality=quality)
    src0 = next(iter(srcs.values()))[0]
    rend = Renderer(src0.raw_w, src0.face)
    t0, total = time.time(), 0
    try:
        for clip, seg, a, b in plan:
            src, w2c = srcs[clip]
            A, scales, ds = segment_views(seg, w2c)
            k = 0
            for fr in frames(clip, src.raw_w, src.face, a, b - a):
                if k >= b - a:
                    break
                yo, uvo = rend(fr, A[k], scales[k], ds[k])
                if sub:
                    yo, uvo = sub.apply((total + k) / FPS, yo, uvo)
                enc.write(yo, uvo)
                k += 1
            if k < b - a:  # short read at the end of a clip: hold the last frame
                log(f"  {clip.name}: {b - a - k} frames short, repeating the last one")
                for _ in range(b - a - k):
                    enc.write(yo, uvo)
            total += b - a
            log(f"  {clip.name} {a / FPS:7.2f}-{b / FPS:7.2f}s  ({total / (time.time() - t0):.0f} fps)")
    finally:
        enc.close()
    return total


def join(out, parts, log=print):
    """Join rendered parts end to end. They come from the same encoder settings, so the video is copied as is;
    the sound is re-encoded so that no AAC priming gap piles up at the seams."""
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        for p in parts:
            f.write("file '" + str(Path(p).resolve()).replace("'", "'\\''") + "'\n")
        lst = f.name
    try:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-map", "0:v",
                        "-map", "0:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                        str(out)], check=True)
    finally:
        Path(lst).unlink()
    log(f"{Path(out).name}: {len(parts)} parts joined")


def main():
    edit = Path(sys.argv[1])
    spec = json.loads(edit.read_text(encoding="utf-8"))
    folder = edit.parent / spec.get("folder", ".")
    outdir = edit.parent / spec.get("out", ".")
    outdir.mkdir(exist_ok=True)
    prefix = spec.get("prefix", "")
    args = sys.argv[2:]
    do_join = "--join" in args
    names = [a for a in args if a != "--join"] or ([] if do_join else list(spec["outputs"]))
    for name in names:
        o = spec["outputs"][name]
        segs, subs = (o["segments"], o.get("subs")) if isinstance(o, dict) else (o, None)
        out = outdir / f"{prefix}{name}.mp4"
        print(f"{out.name}: {len(segs)} segments", flush=True)
        render(out, segs, folder, quality=spec.get("quality", 24), log=lambda s: print(s, flush=True),
               subs=edit.parent / subs if subs else None)
    if (do_join or not args) and "final" in spec:
        fin = spec["final"]
        join(outdir / f"{prefix}{fin['name']}.mp4", [outdir / f"{prefix}{p}.mp4" for p in fin["parts"]],
             log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
