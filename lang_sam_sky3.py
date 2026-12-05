"""
Fast batch sky removal with pre-enhancement -> transparent PNG (SegFormer, ADE20K "sky").

Install:
    pip install transformers torch opencv-python numpy

Pipeline (all stages overlap, so the GPU is rarely idle):
    loader threads : read image + enhance (dehaze / CLAHE / saturation / sharpen)
    main thread    : batched fp16 SegFormer inference, GPU-side resize + threshold
    worker threads : specks removal, fast GrabCut, erase sky pixels, PNG save
"""

import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

# ----------------------------- CONFIG ---------------------------------------
INPUT_DIR = r"D:\SkyRemoval\lang-segment-anything\SGM-LowerParel_frames"
OUTPUT_DIR = r"D:\SkyRemoval\lang-segment-anything\SGM-LowerParel_frames_NO_SKY"

# Speed/quality: b5 = best, b2 = ~3x faster ("nvidia/segformer-b2-finetuned-ade-512-512")
MODEL_NAME = "nvidia/segformer-b5-finetuned-ade-640-640"
MODEL_INPUT_HW = (640, 1280)   # (H, W) fed to the model; keeps wide aspect ratio
BATCH_SIZE = 4                 # lower to 1-2 if you hit CUDA out-of-memory
LOAD_WORKERS = 3               # threads reading + enhancing images
POST_WORKERS = 4               # threads doing mask cleanup + PNG saving
PREFETCH_BATCHES = 2           # how many batches to load ahead
POST_WINDOW = 8                # max images waiting to be saved (bounds RAM)

# ---- Sky mask ----
THRESH = 0.5            # lower (0.35-0.4) removes more sky; higher (0.6) protects buildings
MIN_AREA_RATIO = 0.0003 # drop sky islands smaller than this fraction of the image
USE_GRABCUT = True      # snap sky edge to real edges (slowest step; set False for max speed)
GRABCUT_BAND = 10       # px (full-res) around the boundary GrabCut may change
GRABCUT_ITERS = 3
GRABCUT_MAX_SIDE = 1280 # GrabCut runs on a downscaled copy for speed
EDGE_SHRINK = 1         # px: removes sky-coloured fringe (0 = off)
FEATHER = 1.2           # soft alpha edge, applied inside the foreground only (0 = hard)

# ---- Enhancement (applied BEFORE sky removal) ----
ENHANCE = True
DEHAZE = False          # dark-channel dehaze: helps hazy skylines, try it on a few images first
DEHAZE_OMEGA = 0.6      # 0..1, dehaze strength
CLAHE_CLIP = 2.0        # local contrast (0 = off)
SATURATION = 1.10       # 1.0 = unchanged
SHARPEN = 0.4           # unsharp amount (0 = off)
SEGMENT_ON = "enhanced" # "enhanced" or "original": which image the model looks at
OUTPUT_ENHANCED = True  # True: save enhanced pixels, False: save original pixels

PNG_COMPRESSION = 1     # 0-9; 1 is much faster than the default 3-6, file is a bit larger
EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
# ----------------------------------------------------------------------------

cv2.setNumThreads(2)  # avoid oversubscription when several worker threads run OpenCV
torch.backends.cudnn.benchmark = True

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


# ============================ ENHANCEMENT ===================================
def dehaze(img_bgr, omega=DEHAZE_OMEGA, t0=0.3, scale=0.25, patch=7):
    """Fast dark-channel-prior dehaze, computed at low resolution."""
    h, w = img_bgr.shape[:2]
    small = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small = small.astype(np.float32) / 255.0
    kernel = np.ones((patch, patch), np.uint8)

    dark = cv2.erode(small.min(axis=2), kernel)
    n = max(1, int(dark.size * 0.001))
    idx = np.argpartition(dark.ravel(), -n)[-n:]
    A = np.clip(small.reshape(-1, 3)[idx].mean(axis=0), 0.4, 1.0)

    t = 1.0 - omega * cv2.erode((small / A).min(axis=2), kernel)
    t = cv2.GaussianBlur(t, (0, 0), 3)
    t = cv2.resize(t, (w, h), interpolation=cv2.INTER_LINEAR)
    t = np.clip(t, t0, 1.0)[..., None]

    out = (img_bgr.astype(np.float32) / 255.0 - A) / t + A
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def enhance(img_bgr):
    img = img_bgr
    if DEHAZE:
        img = dehaze(img)
    if CLAHE_CLIP > 0:
        l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
        l = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(8, 8)).apply(l)
        img = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    if SATURATION != 1.0:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv[..., 1] = cv2.convertScaleAbs(hsv[..., 1], alpha=SATURATION)
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    if SHARPEN > 0:
        blur = cv2.GaussianBlur(img, (0, 0), 1.5)
        img = cv2.addWeighted(img, 1.0 + SHARPEN, blur, -SHARPEN, 0)
    return img


def load_and_enhance(path):
    data = np.fromfile(str(path), dtype=np.uint8)           # unicode-safe on Windows
    orig = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if orig is None:
        raise IOError("could not decode image")
    enh = enhance(orig) if ENHANCE else orig
    seg_img = enh if SEGMENT_ON == "enhanced" else orig
    out_img = enh if OUTPUT_ENHANCED else orig
    return path, seg_img, out_img


# ============================== MODEL =======================================
def load_model(device):
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_NAME).eval().to(device)
    if device == "cuda":
        model = model.half()
    sky_id = next(i for i, n in model.config.id2label.items() if n.lower() == "sky")
    return model, int(sky_id)


@torch.no_grad()
def predict_sky_masks(imgs_bgr, model, sky_id, device):
    """Batched inference. Returns a list of uint8 masks (255 = sky) at each image's own size."""
    dtype = torch.float16 if device == "cuda" else torch.float32
    mean = torch.tensor(_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(_STD, device=device).view(1, 3, 1, 1)

    batch = []
    for bgr in imgs_bgr:
        t = torch.from_numpy(np.ascontiguousarray(bgr[..., ::-1])).to(device)  # BGR -> RGB
        t = t.permute(2, 0, 1)[None].float() / 255.0
        t = F.interpolate(t, size=MODEL_INPUT_HW, mode="bilinear",
                          align_corners=False, antialias=True)
        batch.append(t)
    x = ((torch.cat(batch) - mean) / std).to(dtype)

    logits = model(pixel_values=x).logits.float()            # (B, C, h/4, w/4) - small
    sky_logit = logits[:, sky_id:sky_id + 1]
    others = logits.clone()
    others[:, sky_id] = float("-inf")
    log_odds = sky_logit - torch.logsumexp(others, dim=1, keepdim=True)  # (B,1,h/4,w/4)

    thr = math.log(THRESH / (1.0 - THRESH))
    masks = []
    for i, bgr in enumerate(imgs_bgr):
        h, w = bgr.shape[:2]
        up = F.interpolate(log_odds[i:i + 1], size=(h, w), mode="bilinear", align_corners=False)
        masks.append(((up[0, 0] > thr).to(torch.uint8) * 255).cpu().numpy())
    return masks


def infer(items, model, sky_id, device):
    """Batch inference with per-image retry on any failure (e.g. CUDA OOM)."""
    try:
        return predict_sky_masks([it[1] for it in items], model, sky_id, device)
    except Exception:
        if device == "cuda":
            torch.cuda.empty_cache()
        results = []
        for it in items:
            try:
                results.extend(predict_sky_masks([it[1]], model, sky_id, device))
            except Exception as e:
                if device == "cuda":
                    torch.cuda.empty_cache()
                results.append(e)
        return results


# ============================ POST-PROCESS ==================================
def remove_small_specks(mask):
    h, w = mask.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(20, int(MIN_AREA_RATIO * h * w))
    keep_ids = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= min_area)
    keep_ids = keep_ids[keep_ids != 0]
    if len(keep_ids) == 0:
        return np.zeros_like(mask)
    return (np.isin(labels, keep_ids).astype(np.uint8)) * 255


def _grabcut_core(img_bgr, sky_mask, band, iters):
    h, w = sky_mask.shape
    if not sky_mask.any() or sky_mask.all():
        return sky_mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
    sure_sky = cv2.erode(sky_mask, k)
    maybe = cv2.dilate(sky_mask, k)

    gc = np.full((h, w), cv2.GC_FGD, np.uint8)
    gc[maybe > 0] = cv2.GC_PR_FGD
    gc[sky_mask > 0] = cv2.GC_PR_BGD
    gc[sure_sky > 0] = cv2.GC_BGD

    if not (np.isin(gc, [cv2.GC_BGD, cv2.GC_PR_BGD]).any()
            and np.isin(gc, [cv2.GC_FGD, cv2.GC_PR_FGD]).any()):
        return sky_mask
    try:
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        cv2.grabCut(img_bgr, gc, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return sky_mask
    return np.isin(gc, [cv2.GC_BGD, cv2.GC_PR_BGD]).astype(np.uint8) * 255


def fast_grabcut(img_bgr, sky):
    """GrabCut on a downscaled copy (much faster), result resized back."""
    h, w = sky.shape
    s = min(1.0, GRABCUT_MAX_SIDE / max(h, w))
    if s >= 1.0:
        return _grabcut_core(img_bgr, sky, GRABCUT_BAND, GRABCUT_ITERS)
    sw, sh = max(1, int(w * s)), max(1, int(h * s))
    small_img = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    small_sky = cv2.resize(sky, (sw, sh), interpolation=cv2.INTER_NEAREST)
    band = max(2, int(round(GRABCUT_BAND * s)))
    refined = _grabcut_core(small_img, small_sky, band, GRABCUT_ITERS)
    refined = cv2.resize(refined, (w, h), interpolation=cv2.INTER_LINEAR)
    return ((refined > 127).astype(np.uint8)) * 255


def postprocess_and_save(path, out_dir, out_img_bgr, sky):
    sky = remove_small_specks(sky)
    if USE_GRABCUT:
        sky = fast_grabcut(out_img_bgr, sky)
        sky = remove_small_specks(sky)

    fg = 255 - sky                                           # 255 = keep, 0 = sky
    if EDGE_SHRINK > 0:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * EDGE_SHRINK + 1, 2 * EDGE_SHRINK + 1))
        fg = cv2.erode(fg, k)

    alpha = cv2.GaussianBlur(fg, (0, 0), FEATHER) if FEATHER > 0 else fg
    alpha = np.minimum(alpha, fg).astype(np.uint8)           # feather only inward

    clean = out_img_bgr.copy()
    clean[fg == 0] = 0                                       # really erase sky pixel data
    bgra = np.dstack([clean, alpha])

    ok, buf = cv2.imencode(".png", bgra, [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION])
    if not ok:
        raise IOError("PNG encode failed")
    (out_dir / f"{path.stem}_transparent_sky.png").write_bytes(buf.tobytes())


# ============================== DRIVER ======================================
def batch_remove_sky(input_folder, output_folder):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    model, sky_id = load_model(device)

    in_dir, out_dir = Path(input_folder), Path(output_folder)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(f for f in in_dir.iterdir() if f.suffix.lower() in EXTS)
    todo = [f for f in files if not (out_dir / f"{f.stem}_transparent_sky.png").exists()]
    total = len(todo)
    print(f"{len(files)} images found, {total} to process (rest already done).")
    if not total:
        return

    batches = [todo[i:i + BATCH_SIZE] for i in range(0, total, BATCH_SIZE)]
    failed, post_pending = [], deque()
    stats = {"done": 0}
    t0 = time.time()

    def finish_one(name, fut):
        try:
            fut.result()
            stats["done"] += 1
            rate = stats["done"] / (time.time() - t0)
            print(f"[{stats['done']}/{total}] OK   {name}   ({rate:.2f} img/s)")
        except Exception as e:
            failed.append(name)
            print(f"FAIL {name}: {e}")

    def reap(drain):
        while post_pending and (drain or len(post_pending) > POST_WINDOW):
            name, fut = post_pending.popleft()
            finish_one(name, fut)

    with ThreadPoolExecutor(LOAD_WORKERS) as loader, ThreadPoolExecutor(POST_WORKERS) as poster:
        def submit_loads(b):
            return b, [loader.submit(load_and_enhance, p) for p in b]

        window = deque(submit_loads(b) for b in batches[:PREFETCH_BATCHES])
        next_i = PREFETCH_BATCHES

        while window:
            b, futs = window.popleft()
            if next_i < len(batches):
                window.append(submit_loads(batches[next_i]))
                next_i += 1

            items = []
            for p, f in zip(b, futs):
                try:
                    items.append(f.result())
                except Exception as e:
                    failed.append(p.name)
                    print(f"FAIL {p.name}: {e}")
            if not items:
                continue

            masks = infer(items, model, sky_id, device)
            for (path, _seg, out_img), m in zip(items, masks):
                if isinstance(m, Exception):
                    failed.append(path.name)
                    print(f"FAIL {path.name}: {m}")
                else:
                    post_pending.append(
                        (path.name, poster.submit(postprocess_and_save, path, out_dir, out_img, m)))
            reap(drain=False)

        reap(drain=True)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s. {stats['done']} ok, {len(failed)} failed.")
    if failed:
        (out_dir / "failed.txt").write_text("\n".join(failed))
        print(f"Failed list saved to {out_dir / 'failed.txt'}")


if __name__ == "__main__":
    batch_remove_sky(INPUT_DIR, OUTPUT_DIR)