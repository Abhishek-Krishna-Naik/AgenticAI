"""
remove_sky_gaps.py - make the sky showing through tree leaves transparent.

Usage:
    pip install opencv-python numpy
    python remove_sky_gaps.py input.png output.png
    python remove_sky_gaps.py input.png output.png --negative
    python remove_sky_gaps.py input.jpg output.png --region 2990,0,3840,1250

Works on any photo (JPG or PNG). If the PNG already has a transparent sky,
that transparency is kept and the gaps between the leaves are added to it.
"""
import argparse
import cv2
import numpy as np


def remove_sky_gaps(img, region=None, v_low=150, v_range=25, s_high=50, s_range=22):
    # 1. Load colour + alpha (add a fully opaque alpha if the image has none)
    if img.shape[2] == 3:
        img = np.dstack([img, np.full(img.shape[:2], 255, np.uint8)])
    bgr = img[..., :3].astype(np.float32)
    alpha = img[..., 3].astype(np.float32) / 255
    h, w = alpha.shape

    hsv = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2HSV).astype(np.float32)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    # 2. Find the trees: green pixels or very dark foliage, then grow that
    #    area so it also covers the holes between the leaves
    veg = (((H > 25) & (H < 95) & (S > 40)) | (V < 90)).astype(np.uint8)
    veg = cv2.morphologyEx(veg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    canopy = cv2.dilate(veg, np.ones((61, 61), np.uint8)) > 0

    # 3. Optional box (x1,y1,x2,y2) to protect buildings and windows
    area = np.ones((h, w), bool)
    if region:
        x1, y1, x2, y2 = region
        area[:] = False
        area[y1:y2, x1:x2] = True

    # 4. Soft sky mask: bright AND colourless = sky.
    #    Ramps (not hard cut-offs) give smooth leaf edges.
    sky_bright = np.clip((V - v_low) / v_range, 0, 1)
    sky_grey = np.clip((s_high - S) / s_range, 0, 1)
    sky = sky_bright * sky_grey * canopy * area

    # 5. Ignore tiny specks - usually shiny leaves, not sky
    hard = (sky > 0.5).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(hard, 8)
    tiny = np.isin(labels, np.where(stats[:, cv2.CC_STAT_AREA] < 6)[0]) & (hard > 0)
    sky[tiny] *= 0.3
    sky = cv2.GaussianBlur(sky, (0, 0), 0.8)

    # 6. Remove the grey sky "halo" from half-transparent leaf edges
    sky_colour = np.median(bgr[(sky > 0.9)], axis=0) if (sky > 0.9).any() else 210
    keep = np.clip(1 - sky, 1e-3, 1)[..., None]
    edge = (sky > 0.02) & (sky < 0.98)
    cleaned = np.clip((bgr - sky_colour * (1 - keep)) / keep, 0, 255)
    bgr[edge] = cleaned[edge]

    # 7. New alpha = old alpha with the sky gaps cut out
    new_alpha = alpha * (1 - sky)
    return np.dstack([bgr, new_alpha * 255]).astype(np.uint8)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("output", help="save as .png to keep transparency")
    p.add_argument("--region", help="x1,y1,x2,y2 box where trees are")
    p.add_argument("--negative", action="store_true", help="also invert colours")
    p.add_argument("--threshold", type=int, default=150,
                   help="brightness where sky starts (lower = remove more)")
    a = p.parse_args()

    img = cv2.imread(a.input, cv2.IMREAD_UNCHANGED)
    region = tuple(map(int, a.region.split(","))) if a.region else None
    out = remove_sky_gaps(img, region, v_low=a.threshold)

    if a.negative:
        out[..., :3] = 255 - out[..., :3]   # negative: flip colours, keep alpha

    # Wipe the hidden colour under transparent pixels. Otherwise apps that
    # ignore transparency still show the old sky.
    alpha = out[..., 3]
    alpha[alpha < 8] = 0
    out[alpha == 0, :3] = 0
    out[..., 3] = alpha

    cv2.imwrite(a.output, out)   # OpenCV writes no EXIF/metadata
    print("Saved", a.output)
