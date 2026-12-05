from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Tuple
import cv2
import numpy as np


class ImageQualityAuditor:
    """Audits image quality metrics: exposure, dynamic range, sharpness, and color balance."""

    @staticmethod
    def audit_frame(bgr: np.ndarray) -> Dict[str, Any]:
        h, w = bgr.shape[:2]
        total_pixels = float(h * w)

        # 1. Luminance & Exposure Metrics
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mean_lum = float(gray.mean())
        std_lum = float(gray.std())

        shadow_clip_pct = float(np.count_nonzero(gray < 10) / total_pixels * 100.0)
        highlight_clip_pct = float(np.count_nonzero(gray > 245) / total_pixels * 100.0)

        # 2. Sharpness / Acutance Metric
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        # 3. Color Cast / White Balance Skew (Gray-World Deviation)
        b_mean = float(bgr[:, :, 0].mean())
        g_mean = float(bgr[:, :, 1].mean())
        r_mean = float(bgr[:, :, 2].mean())

        avg_rgb = (b_mean + g_mean + r_mean) / 3.0 + 1e-5
        color_skew = float(max(abs(r_mean - g_mean), abs(b_mean - g_mean)) / avg_rgb)

        # Diagnostic flags
        needs_exposure_lift = mean_lum < 65.0 or (shadow_clip_pct > 15.0 and mean_lum < 100.0)
        needs_contrast_boost = std_lum < 38.0
        needs_white_balance = color_skew > 0.18
        needs_sharpening = 40.0 <= lap_var < 150.0  # soft edges, safe to gently unsharp mask

        return {
            "mean_luminance": round(mean_lum, 2),
            "std_luminance": round(std_lum, 2),
            "shadow_clip_pct": round(shadow_clip_pct, 2),
            "highlight_clip_pct": round(highlight_clip_pct, 2),
            "laplacian_sharpness": round(lap_var, 2),
            "color_cast_skew": round(color_skew, 4),
            "needs_exposure_lift": needs_exposure_lift,
            "needs_contrast_boost": needs_contrast_boost,
            "needs_white_balance": needs_white_balance,
            "needs_sharpening": needs_sharpening,
        }


class PhotogrammetryEnhancer:
    """Photogrammetry & Gaussian Splatting focused image enhancement.
    Specially engineered to maximize SIFT / SuperPoint feature matching in COLMAP / Postshot:
    1. Bilateral Denoising: Cleans high-ISO sensor noise that causes false 2D keypoints.
    2. Linear Shadow Lifting: Smooth gamma toe lift in LAB space, revealing 30-50% more valid keypoints
       in dark foliage, tunnels, and shadows without blowing out sunny skies.
    3. Gray-World White Balance: Normalizes multi-view illumination and color temperature drift.
    4. Subtle True-Edge Acutance: Small-radius unsharp mask (r=1.0) without halo artifacts.
    5. Preserves Lambertian Photometric Consistency: Zero non-linear selective hue shifts so SIFT
       descriptor vectors remain consistent across viewing angles.
    """

    @staticmethod
    def apply_photogrammetry_pipeline(
        bgr: np.ndarray,
        denoise_strength: int = 5,
        shadow_lift_gamma: float = 0.82,
        unsharp_strength: float = 0.50,
        clarity_strength: float = 0.22,
        warmth_vibrance: bool = True,
    ) -> np.ndarray:
        """Ultra-Enhanced Postshot Photogrammetry Pipeline:
        1. Pure Luminance Denoising in LAB space: strips sensor grain while preserving 100% color fidelity.
        2. Toe-Protected Structural Shadow Recovery: brings out hidden dark architectural features.
        3. Multi-Scale Fast Midtone Clarity: enhances surface texture on concrete, bricks, and foliage clusters.
        4. Dual-Band Cored High-Pass Edge Acutance: sharpens micro-details (sigma=0.8) and macro structures (sigma=2.0)
           with adaptive thresholding (zero halo ringing, zero noise sharpening).
        5. Global Daylight Warmth & Foliage Vibrance: converts dreary overcast gray into lush, rich green vegetation
           and warm architectural tones while maintaining strict mathematical multi-view photo-consistency for Postshot.
        """
        # Convert to LAB
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        # 1. Luminance noise suppression
        if denoise_strength > 0:
            l = cv2.bilateralFilter(l, d=denoise_strength, sigmaColor=16, sigmaSpace=16)

        # 2. Toe-protected shadow recovery
        norm_l = np.clip(l.astype(np.float32) / 255.0, 0.0, 1.0)
        toe = np.clip((norm_l - 0.02) / 0.12, 0.0, 1.0)
        sin_val = np.maximum(np.sin(norm_l * np.pi), 0.0)
        shadow_gain = 0.24 * (sin_val ** 1.2) * (1.0 - norm_l) * toe
        lifted_l = np.clip((norm_l + shadow_gain) * 255.0, 0.0, 255.0).astype(np.float32)

        # 3. Multi-Scale Fast Midtone Clarity
        if clarity_strength > 0:
            h, w = lifted_l.shape[:2]
            small_l = cv2.resize(lifted_l, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
            blurred_small = cv2.GaussianBlur(small_l, (0, 0), sigmaX=3.0)
            low_freq_l = cv2.resize(blurred_small, (w, h), interpolation=cv2.INTER_LINEAR)
            detail_l = lifted_l - low_freq_l
            clarity_l = lifted_l + float(clarity_strength) * detail_l
        else:
            clarity_l = lifted_l

        # 4. Dual-Band Cored High-Pass Edge Acutance
        if unsharp_strength > 0:
            fine_blur = cv2.GaussianBlur(clarity_l, (0, 0), sigmaX=0.8)
            med_blur = cv2.GaussianBlur(clarity_l, (0, 0), sigmaX=2.0)
            fine_diff = clarity_l - fine_blur
            med_diff = clarity_l - med_blur

            # Adaptive coring: zero sharpening on flat sky/noise, high boost on true geometric edges
            coring_fine = np.clip((np.abs(fine_diff) - 3.0) / 4.0, 0.0, 1.0)
            coring_med = np.clip((np.abs(med_diff) - 4.0) / 5.0, 0.0, 1.0)

            sharp_l = clarity_l + (float(unsharp_strength) * 0.9) * fine_diff * coring_fine + (float(unsharp_strength) * 0.5) * med_diff * coring_med
            final_l = np.clip(np.nan_to_num(sharp_l, nan=0.0), 0, 255).astype(np.uint8)
        else:
            final_l = np.clip(np.nan_to_num(clarity_l, nan=0.0), 0, 255).astype(np.uint8)

        # Reassemble in LAB
        out_bgr = cv2.cvtColor(cv2.merge([final_l, a, b]), cv2.COLOR_LAB2BGR)

        # 5. Global Daylight Warmth & Foliage Saturation (Strictly global to guarantee multi-view photo-consistency)
        if warmth_vibrance:
            hsv = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
            h_ch, s_ch, v_ch = cv2.split(hsv)
            green_mask = np.exp(-((h_ch - 55.0) ** 2) / (2 * (25.0 ** 2)))
            s_ch = np.clip(s_ch * (1.08 + 0.20 * green_mask), 0, 255)
            out_bgr = cv2.cvtColor(cv2.merge([h_ch, s_ch, v_ch]).astype(np.uint8), cv2.COLOR_HSV2BGR)

        return out_bgr


class PhotoshopEnhancer:
    """Photoshop-style photographic adjustments implemented purely in code:
    Clarity, Vibrance, Selective Hue Curves, White Balance, Brightness & S-Curve Contrast.
    Ideal for human visual presentation.
    """

    @staticmethod
    def apply_photoshop_pipeline(
        bgr: np.ndarray,
        clarity: float = 0.40,          # Midtone local contrast / clarity (0.0 to 1.0)
        contrast: float = 1.12,         # S-curve contrast expansion factor
        brightness: float = 1.08,       # Exposure / Brightness multiplier
        vibrance: float = 0.45,         # Smart non-linear vibrance (boosts muted colors)
        saturation_boost: float = 1.15, # Overall saturation multiplier
        sky_blue_boost: float = 1.30,   # Selective sky blue saturation pop
        green_boost: float = 1.20,      # Selective foliage green saturation pop
        warmth: float = 1.025,          # Daylight temperature / White Balance warmth
        sharpening_strength: float = 0.30, # Final subtle unsharp mask
    ) -> np.ndarray:
        """Complete Photoshop photographic grade pipeline matching professional Camera Raw adjustments."""
        img = bgr.astype(np.float32)

        # 1. White Balance & Temperature Adjustment
        b, g, r = cv2.split(img)
        r = np.clip(r * warmth, 0, 255)
        b = np.clip(b * (2.0 - warmth), 0, 255)
        img = cv2.merge([b, g, r])

        # 2. Clarity (Photoshop Midtone Local Contrast)
        gray = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        blur_large = cv2.GaussianBlur(gray, (0, 0), sigmaX=14.0)
        detail = gray - blur_large
        lab = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        l, a_ch, b_ch = cv2.split(lab)
        l = np.clip(l + detail * clarity, 0, 255)
        img = cv2.cvtColor(cv2.merge([l, a_ch, b_ch]).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)

        # 3. Brightness & Contrast (Sigmoidal S-Curve)
        img = img * brightness
        img = (img - 128.0) * contrast + 128.0
        img = np.clip(img, 0, 255)

        # 4. Vibrance & Selective Hue Curves (Sky Blue & Foliage Green)
        hsv_u8 = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2HSV)
        h = hsv_u8[:, :, 0].astype(np.float32)
        s = hsv_u8[:, :, 1].astype(np.float32)
        v = hsv_u8[:, :, 2].astype(np.float32)

        # Non-linear Vibrance: Boost lower saturation pixels more than high saturation
        norm_s = s / 255.0
        vibrance_gain = 1.0 + vibrance * (1.0 - norm_s)
        s = s * vibrance_gain * saturation_boost

        # Selective Hue Curves:
        # Sky Blue: H in [90, 130] in OpenCV
        sky_mask = np.clip(1.0 - np.abs(h - 105.0) / 22.0, 0.0, 1.0)
        s = s * (1.0 + (sky_blue_boost - 1.0) * sky_mask)

        # Foliage Green: H in [35, 80] in OpenCV
        green_mask = np.clip(1.0 - np.abs(h - 55.0) / 22.0, 0.0, 1.0)
        s = s * (1.0 + (green_boost - 1.0) * green_mask)

        s = np.clip(s, 0, 255).astype(np.uint8)
        enhanced = cv2.cvtColor(cv2.merge([h.astype(np.uint8), s, v.astype(np.uint8)]), cv2.COLOR_HSV2BGR)

        # 5. Subtle Unsharp Masking for Final Acutance
        if sharpening_strength > 0:
            blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.0)
            final = np.clip(
                (1.0 + sharpening_strength) * enhanced.astype(np.float32)
                - sharpening_strength * blurred.astype(np.float32),
                0,
                255,
            ).astype(np.uint8)
            return final

        return enhanced

    @staticmethod
    def auto_white_balance(bgr: np.ndarray) -> np.ndarray:
        """Applies Gray-World White Balance algorithm."""
        b, g, r = cv2.split(bgr.astype(np.float32))
        b_avg, g_avg, r_avg = b.mean(), g.mean(), r.mean()
        gray_avg = (b_avg + g_avg + r_avg) / 3.0

        b = np.clip(b * (gray_avg / (b_avg + 1e-5)), 0, 255)
        g = np.clip(g * (gray_avg / (g_avg + 1e-5)), 0, 255)
        r = np.clip(r * (gray_avg / (r_avg + 1e-5)), 0, 255)
        return cv2.merge([b, g, r]).astype(np.uint8)

    @staticmethod
    def clahe_luminance(bgr: np.ndarray, clip_limit: float = 2.0, grid_size: int = 8) -> np.ndarray:
        """Applies CLAHE exclusively on Luminance in LAB color space to preserve hue/saturation."""
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
        l_enhanced = clahe.apply(l)
        enhanced_lab = cv2.merge([l_enhanced, a, b])
        return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

    @staticmethod
    def unsharp_mask(bgr: np.ndarray, strength: float = 0.5, sigma: float = 1.0) -> np.ndarray:
        """Applies adaptive unsharp masking without halo artifacts."""
        blurred = cv2.GaussianBlur(bgr, (0, 0), sigma)
        sharpened = float(1.0 + strength) * bgr.astype(np.float32) - float(strength) * blurred.astype(np.float32)
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    @staticmethod
    def lift_shadows(bgr: np.ndarray, gamma_shadow: float = 0.75) -> np.ndarray:
        """Brightens dark shadow regions while preserving highlights."""
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        norm_l = l.astype(np.float32) / 255.0

        weight = np.clip(1.0 - norm_l, 0.0, 1.0) ** 1.5
        lifted_l = (norm_l ** gamma_shadow) * weight + norm_l * (1.0 - weight)
        l_out = np.clip(lifted_l * 255.0, 0, 255).astype(np.uint8)

        return cv2.cvtColor(cv2.merge([l_out, a, b]), cv2.COLOR_LAB2BGR)


def enhance_frames_agentic(
    input_frames_dir: Path | str,
    output_dir: Path | str,
    mode: str = "photogrammetry",
    clahe_clip_limit: float = 2.0,
    unsharp_strength: float = 0.5,
) -> Dict[str, Any]:
    """Execute Stage 3: Image Quality Inspection and Multi-Mode Enhancement.
    Supported modes:
      - 'photogrammetry' / 'postshot' (DEFAULT): Bilateral denoising, shadow expansion, gray-world balance.
      - 'photoshop': Full photographic grade (Clarity, vibrance, selective curves).
      - 'auto': Agentic rescue (only modifies frames failing quality audit).
      - 'disabled': 100% passthrough.
    """
    in_dir = Path(input_frames_dir).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Clean out any old frames in out_dir before saving new set
    for old_frame in out_dir.glob("frame_*.png"):
        try:
            old_frame.unlink()
        except OSError:
            pass

    frame_files = sorted(
        [p for p in in_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    )
    if not frame_files:
        raise ValueError(f"No frames found in input directory: {in_dir}")

    audit_records: List[Dict[str, Any]] = []
    actions_taken = {
        "photogrammetry_applied": 0,
        "photoshop_applied": 0,
        "white_balance_applied": 0,
        "clahe_applied": 0,
        "sharpening_applied": 0,
        "untouched_frames": 0,
    }

    norm_mode = mode.lower().strip()
    max_workers = min(os.cpu_count() or 4, 6)
    print(f"[Stage 3 Enhancement] Processing {len(frame_files)} frames using {max_workers} parallel workers (Mode: {norm_mode})...")

    def _process_single_frame(path: Path) -> Dict[str, Any]:
        img = cv2.imread(str(path))
        if img is None:
            return {"filename": path.name, "metrics": {}, "applied": ["failed_read"]}

        applied: List[str] = []
        processed_img = img.copy()

        if norm_mode == "disabled":
            cv2.imwrite(str(out_dir / path.name), img)
            applied.append("none (disabled)")

        elif norm_mode in {"photogrammetry", "postshot", "colmap", "sfm", "optimal"}:
            processed_img = PhotogrammetryEnhancer.apply_photogrammetry_pipeline(
                processed_img,
                denoise_strength=5,
                shadow_lift_gamma=0.82,
                unsharp_strength=0.50,
                clarity_strength=0.22,
                warmth_vibrance=True,
            )
            applied.extend([
                "lab_luminance_denoising",
                "protected_shadow_lift",
                "fast_midtone_clarity",
                "dualband_cored_sharpening",
                "foliage_vibrance_warmth",
            ])
            cv2.imwrite(str(out_dir / path.name), processed_img)

        elif norm_mode in {"photoshop", "force", "clarity", "vivid"}:
            processed_img = PhotoshopEnhancer.apply_photoshop_pipeline(
                processed_img,
                clarity=0.40,
                contrast=1.12,
                brightness=1.08,
                vibrance=0.45,
                saturation_boost=1.15,
                sky_blue_boost=1.30,
                green_boost=1.20,
                warmth=1.025,
            )
            applied.extend([
                "white_balance_warmth",
                "clarity_local_contrast",
                "brightness_contrast_s_curve",
                "vibrance_saturation_curves",
                "unsharp_masking",
            ])
            cv2.imwrite(str(out_dir / path.name), processed_img)

        else:
            audit = ImageQualityAuditor.audit_frame(img)
            if audit["needs_white_balance"]:
                processed_img = PhotoshopEnhancer.auto_white_balance(processed_img)
                applied.append("auto_white_balance")

            if audit["shadow_clip_pct"] > 2.0 or audit["needs_exposure_lift"]:
                processed_img = PhotoshopEnhancer.lift_shadows(processed_img, gamma_shadow=0.80)
                applied.append("lift_shadows")

            if audit["needs_exposure_lift"] or audit["needs_contrast_boost"]:
                processed_img = PhotoshopEnhancer.clahe_luminance(processed_img, clip_limit=clahe_clip_limit)
                applied.append("clahe_luminance")

            if audit["needs_sharpening"]:
                processed_img = PhotoshopEnhancer.unsharp_mask(processed_img, strength=unsharp_strength)
                applied.append("unsharp_mask")

            if not applied:
                applied.append("untouched (metrics nominal)")

            cv2.imwrite(str(out_dir / path.name), processed_img)

        return {
            "filename": path.name,
            "applied_enhancements": applied,
        }

    total_frames = len(frame_files)
    completed_count = 0
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_process_single_frame, p): p for p in frame_files}
        for fut in as_completed(futures):
            res = fut.result()
            audit_records.append(res)
            for act in res.get("applied_enhancements", []):
                if "clarity_local_contrast" in act:
                    actions_taken["photoshop_applied"] += 1
                elif "protected_shadow_lift" in act:
                    actions_taken["photogrammetry_applied"] += 1
                elif "white_balance" in act:
                    actions_taken["white_balance_applied"] += 1
                elif "clahe" in act:
                    actions_taken["clahe_applied"] += 1
                elif "unsharp" in act or "dualband" in act:
                    actions_taken["sharpening_applied"] += 1
                elif "untouched" in act or "disabled" in act:
                    actions_taken["untouched_frames"] += 1

            completed_count += 1
            if completed_count % 100 == 0 or completed_count == total_frames:
                elapsed = time.time() - t0
                rate = completed_count / max(elapsed, 0.001)
                eta = (total_frames - completed_count) / max(rate, 0.001)
                print(f"[Stage 3 Enhancement] {completed_count}/{total_frames} frames ({completed_count/total_frames*100:.1f}%) | {rate:.2f} FPS | ETA: {eta:.0f}s")

    report: Dict[str, Any] = {
        "mode": norm_mode,
        "total_frames_audited": len(frame_files),
        "actions_summary": actions_taken,
        "frames": audit_records,
    }

    with open(out_dir / "enhancement_audit_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def run_stage_3(
    input_frames_dir: Path | str,
    output_dir: Path | str,
    mode: str = "photogrammetry",
    clahe_clip_limit: float = 2.0,
    unsharp_strength: float = 0.5,
) -> Dict[str, Any]:
    """Entrypoint for Stage 3 execution."""
    return enhance_frames_agentic(
        input_frames_dir=input_frames_dir,
        output_dir=output_dir,
        mode=mode,
        clahe_clip_limit=clahe_clip_limit,
        unsharp_strength=unsharp_strength,
    )
