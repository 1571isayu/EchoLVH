"""延伸實驗：從「單張圖」改成「整段影片」，量測會不會更準？

不用重新訓練：拿現在部署的模型（checkpoints/best.pt，v3d）對 test 影片的「每一格」都預測一次，
再比較幾種取值方法，誤差都跟醫師在標註那一格量的值比（test 同一批 325 支，與 v3 消融實驗相同）。

  A 單張（標註那格）       ：跟現在 App 一樣，只看醫師標註的那一格 → 應該重現 v3d 的結果
  B 標註那格 ±2 格取中位數  ：同一次心跳的前後幾格一起看，抵消單格的雜訊
  C 自動找舒張末期（一格）   ：不告訴模型是哪一格，從 LVID 曲線的高峰（心室最大＝舒張末期）挑模型最有把握的那格
  D 多次心跳取中位數        ：每個舒張末期高峰都量，再取中位數（醫師實務上量 2–3 次心跳平均）

另外記錄「自動找到的舒張末期」離醫師標註那格差幾格。

用法（在 ml/ 資料夾，跟 03_extract_frames.py 一樣的環境）：
  python 07_video_eval.py --limit 5        # 先跑 5 支確認沒問題（約 1 分鐘）
  python 07_video_eval.py                  # 全部 test（約 325 支）；中斷後重跑會從斷點繼續
輸出：outputs/video_eval/
  summary.md          四種方法的 MAE 與肥厚判斷準確率（可直接貼進報告）
  per_video.csv       每支影片、每種方法的量測值
  curves/<ID>.npz     每格的 4 個點、信心度（之後畫圖用）
  example_curves.png  幾支影片的 LVID 曲線：標註那格、自動找到的舒張末期
"""
import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJECT))
from common import avi_index, diastolic_table, load_measurements, open_zip  # noqa: E402
from backend.app.model import KeypointModel, decode, to_prob  # noqa: E402

SEGS = [("LVPWd", 0, 1), ("LVIDd", 1, 2), ("IVSd", 2, 3)]
NAMES = ["IVSd", "LVIDd", "LVPWd"]
THR = 1.1

ap = argparse.ArgumentParser()
ap.add_argument("--zip", default=next((str(c) for c in [PROJECT / "EchoNet-LVH.zip", PROJECT.parent / "EchoNet-LVH.zip"] if c.exists()),
                                         str(PROJECT / "EchoNet-LVH.zip")))
ap.add_argument("--video-dir", default="", help="改從資料夾讀影片（裡面放 <ID>.avi 與 MeasurementsList.csv），不用整個 zip")
ap.add_argument("--model", default=str(PROJECT / "checkpoints" / "best.pt"))
ap.add_argument("--out", default=str(PROJECT / "outputs" / "video_eval"))
ap.add_argument("--split", default="test")
ap.add_argument("--limit", type=int, default=0, help="只跑前幾支（0 = 全部）")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--window", type=int, default=2, help="方法 B：標註那格前後各幾格")
args = ap.parse_args()

if not args.video_dir and not Path(args.zip).exists():
    raise SystemExit(f"找不到資料集 zip：{args.zip}\n請用 --zip 指定 EchoNet-LVH.zip 的位置（03_extract_frames.py 用的同一個檔）")
if not Path(args.model).exists():
    raise SystemExit(f"找不到模型：{args.model}\n請用 --model 指定 best.pt（後端用的同一個檔）")

out = Path(args.out); (out / "curves").mkdir(parents=True, exist_ok=True)
model = KeypointModel(Path(args.model))
assert model.loaded, "模型沒有載入成功"
dev = model.device
print(f"模型：{model.info}  裝置：{dev}")

if args.video_dir:
    vd = Path(args.video_dir)
    zf = None
    videos = {p.stem: p for p in vd.glob("*.avi")}
    _m = pd.read_csv(vd / "MeasurementsList.csv", index_col=0)
    _m["Frames"] = pd.to_numeric(_m["Frames"], errors="coerce")
    t = diastolic_table(_m)
else:
    zf = open_zip(args.zip)
    videos = avi_index(zf)
    t = diastolic_table(load_measurements(zf))
t = t[(t.gap1 <= 3) & (t.gap2 <= 3) & (t.split == args.split)]   # 與 03_extract_frames.py 相同的篩選 → 同一批 test
if args.limit:
    t = t.iloc[:args.limit]
print(f"{args.split} 影片：{len(t)} 支")


def read_video(zip_path):
    if zf is None:
        return read_file(str(zip_path))
    data = zf.read(zip_path)
    fd, tmp = tempfile.mkstemp(suffix=".avi")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        cap = cv2.VideoCapture(tmp)
        frames = []
        while True:
            ok, img = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        cap.release()
    finally:
        os.remove(tmp)
    return frames


def read_file(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    cap.release()
    return frames


@torch.no_grad()
def predict_frames(frames):
    pts_all, conf_all = [], []
    for i in range(0, len(frames), args.batch):
        xs, scales = zip(*[model.preprocess(f) for f in frames[i:i + args.batch]])
        x = torch.stack(xs).to(dev)
        prob = to_prob(model.net(x).float())
        pts = decode(prob).cpu().numpy() / np.array(scales)[:, None, None]
        pts_all.append(pts)
        conf_all.append(prob.flatten(2).max(-1).values.min(-1).values.cpu().numpy())   # 4 個點裡最沒把握的那個
    return np.concatenate(pts_all), np.concatenate(conf_all)


def measure(pts, cm_per_px):
    """pts: (N,4,2) → (N,3) 依 NAMES 順序（IVSd, LVIDd, LVPWd），公分"""
    d = {n: np.linalg.norm(pts[:, b] - pts[:, a], axis=-1) * cm_per_px for n, a, b in SEGS}
    return np.stack([d[n] for n in NAMES], -1)


def smooth(x, k):
    if k <= 1 or len(x) < k:
        return x
    pad = np.pad(x, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def find_peaks(x, min_dist, prominence):
    """簡單找高峰：比左右 min_dist 範圍內都大，且比兩側最低點高出 prominence。"""
    peaks = []
    n = len(x)
    for i in range(n):
        lo, hi = max(0, i - min_dist), min(n, i + min_dist + 1)
        if x[i] < x[lo:hi].max() or (peaks and i - peaks[-1] < min_dist):
            continue
        left = x[max(0, i - 2 * min_dist):i + 1].min()
        right = x[i:min(n, i + 2 * min_dist + 1)].min()
        if x[i] - max(left, right) >= prominence:
            peaks.append(i)
    return peaks


rows, t0 = [], time.time()
for k, (vid, r) in enumerate(t.iterrows(), 1):
    cache = out / "curves" / f"{vid}.npz"
    if vid not in videos and not cache.exists():
        print(f"  缺影片 {vid}，略過"); continue
    if cache.exists():
        z = np.load(cache)
        pts, conf = z["pts"], z["conf"]
    else:
        frames = read_video(videos[vid])
        if not frames:
            print(f"  讀不到影片 {vid}，略過"); continue
        pts, conf = predict_frames(frames)
        np.savez_compressed(cache, pts=pts.astype(np.float32), conf=conf.astype(np.float32))
    n = len(pts)
    f = int(r.frame)
    if f >= n:
        print(f"  {vid}：標註在第 {f} 格但影片只有 {n} 格，略過"); continue
    m = measure(pts, r.cm_per_px)              # (N,3)
    fps = float(r.FPS) if pd.notna(r.FPS) and r.FPS > 0 else 50.0

    # ---- 找舒張末期：LVID 曲線的高峰 ----
    lvid = smooth(m[:, 1], max(1, int(round(fps * 0.06))) | 1)
    peaks = find_peaks(lvid, max(2, int(fps * 0.3)), prominence=0.05 * np.median(lvid))
    if not peaks:
        peaks = [int(np.argmax(lvid))]
    pc = conf[peaks]
    good = [p for p, c in zip(peaks, pc) if c >= 0.5 * pc.max()]   # 太沒把握的高峰（影像糊、切面跑掉）不用

    lo, hi = max(0, f - args.window), min(n, f + args.window + 1)
    res = {
        "A": m[f],
        "B": np.median(m[lo:hi], 0),
        "C": m[peaks[int(np.argmax(pc))]],
        "D": np.median(m[good], 0),
    }
    row = {"id": vid, "frames": n, "fps": fps, "label_frame": f, "n_peaks": len(peaks), "n_used": len(good),
           "peak_dist": int(min(abs(p - f) for p in peaks)), "auto_frame": int(peaks[int(np.argmax(pc))])}
    for j, nm in enumerate(NAMES):
        row[f"true_{nm}"] = r[nm]
        for key, v in res.items():
            row[f"{key}_{nm}"] = float(v[j])
    rows.append(row)
    if k % 10 == 0 or k == len(t):
        el = time.time() - t0
        print(f"  {k}/{len(t)}  已用 {el/60:.1f} 分，預估還要 {el/k*(len(t)-k)/60:.1f} 分")

df = pd.DataFrame(rows)
df.to_csv(out / "per_video.csv", index=False)

# ---- 統計 ----
LABEL = {"A": "A 單張（標註那格，現在的 App）", "B": f"B 標註那格 ±{args.window} 格取中位數",
         "C": "C 自動找舒張末期（一格）", "D": "D 多次心跳取中位數"}
truth = df[[f"true_{n}" for n in NAMES]].to_numpy()
lt = np.maximum(truth[:, 0], truth[:, 2]) >= THR
lines = [f"# 影片實驗結果（{args.split} {len(df)} 支，模型 {model.info.get('run')}）", "",
         "| 方法 | IVSd | LVIDd | LVPWd | 平均 | 肥厚判斷準確率 |", "| --- | --- | --- | --- | --- | --- |"]
for key in "ABCD":
    p = df[[f"{key}_{n}" for n in NAMES]].to_numpy()
    mae = np.abs(p - truth).mean(0) * 10
    lp = np.maximum(p[:, 0], p[:, 2]) >= THR
    lines.append(f"| {LABEL[key]} | {mae[0]:.2f} | {mae[1]:.2f} | {mae[2]:.2f} | {mae.mean():.2f} | {(lp == lt).mean():.1%} |")
pd_ = df.peak_dist
lines += ["", "誤差單位 mm（越小越好）。", "",
          f"- 每支影片平均 {df.frames.mean():.0f} 格、找到 {df.n_peaks.mean():.1f} 個舒張末期高峰（用了 {df.n_used.mean():.1f} 個）",
          f"- 自動找到的舒張末期離醫師標註那格：中位數 {pd_.median():.0f} 格；≤2 格 {(pd_ <= 2).mean():.0%}、≤5 格 {(pd_ <= 5).mean():.0%}",
          f"- 執行時間 {(time.time()-t0)/60:.1f} 分鐘"]
txt = "\n".join(lines)
(out / "summary.md").write_text(txt, encoding="utf-8")
print("\n" + txt)

# ---- 畫幾支影片的 LVID 曲線（報告用）----
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for fam in ["Microsoft JhengHei", "Noto Sans CJK TC", "PingFang TC", "Heiti TC"]:
        if any(fam in f.name for f in matplotlib.font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = fam; break
    plt.rcParams["axes.unicode_minus"] = False
    ex = df.sort_values("n_peaks", ascending=False).head(3)
    fig, axes = plt.subplots(len(ex), 1, figsize=(10, 2.6 * len(ex)), squeeze=False)
    for ax, (_, r) in zip(axes[:, 0], ex.iterrows()):
        z = np.load(out / "curves" / f"{r.id}.npz")
        cmpp = t.loc[r.id, "cm_per_px"]
        lv = measure(z["pts"], cmpp)[:, 1] * 10
        ax.plot(lv, color="#4A86C5", lw=1.5, label="模型逐格量的 LVID")
        ax.axvline(r.label_frame, color="#0E2F5C", ls="--", label="醫師標註那格")
        ax.plot(r.auto_frame, lv[int(r.auto_frame)], "o", color="#E07A3F", label="自動找到的舒張末期")
        ax.set_ylabel("LVID (mm)"); ax.set_title(r.id, fontsize=9, loc="left")
    axes[0, 0].legend(fontsize=8, loc="upper right"); axes[-1, 0].set_xlabel("畫面（格）")
    fig.tight_layout(); fig.savefig(out / "example_curves.png", dpi=150)
    print("圖：", out / "example_curves.png")
except Exception as e:  # 畫圖失敗不影響結果
    print("畫圖略過：", e)
