from __future__ import annotations
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image, ExifTags

from core.config import load_config


def compute_laplacian_blur_score(image_gray: np.ndarray) -> float:
    """Computes variance of the Laplacian as a focus / sharpness measure."""
    return float(cv2.Laplacian(image_gray, cv2.CV_64F).var())


def compute_optical_velocity(img1_gray: np.ndarray, img2_gray: np.ndarray) -> float:
    """Computes median optical flow pixel velocity between two frames (downscaled for speed)."""
    h, w = 180, 320
    s1 = cv2.resize(img1_gray, (w, h))
    s2 = cv2.resize(img2_gray, (w, h))
    flow = cv2.calcOpticalFlowFarneback(s1, s2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    return float(np.median(mag))


def compute_structural_similarity(img1_gray: np.ndarray, img2_gray: np.ndarray) -> float:
    """Computes fast structural similarity index (SSIM) between two grayscale images."""
    h, w = 256, 256
    s1 = cv2.resize(img1_gray, (w, h)).astype(np.float32)
    s2 = cv2.resize(img2_gray, (w, h)).astype(np.float32)

    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    mu1 = cv2.GaussianBlur(s1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(s2, (11, 11), 1.5)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(s1 * s1, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(s2 * s2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(s1 * s2, (11, 11), 1.5) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return float(np.clip(ssim_map.mean(), 0.0, 1.0))


def save_frame_with_metadata(
    output_path: Path,
    bgr_image: np.ndarray,
    timestamp_sec: float,
    camera_model: str = "AgenticGS Camera",
) -> None:
    """Saves frame with embedded EXIF metadata tags readable by photogrammetry / Postshot."""
    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)

    try:
        exif = pil_img.getexif()
        exif[ExifTags.Base.Make] = "Agentic Gaussian Splatting"
        exif[ExifTags.Base.Model] = camera_model
        exif[ExifTags.Base.Software] = "AgenticGS Platform v1.0"
        exif[ExifTags.Base.ImageDescription] = f"PTS: {timestamp_sec:.4f}s"
        pil_img.save(str(output_path), exif=exif)
    except Exception:
        cv2.imwrite(str(output_path), bgr_image)


def _resolve_ffmpeg_bin(custom_path: Optional[str] = None) -> Optional[str]:
    """Finds a valid FFmpeg executable from custom path, config, or system PATH."""
    if custom_path and Path(custom_path).exists():
        return str(custom_path)

    try:
        cfg = load_config()
        cfg_ffmpeg = cfg.get("tools", {}).get("ffmpeg_path")
        if cfg_ffmpeg and Path(cfg_ffmpeg).exists():
            return str(cfg_ffmpeg)
    except Exception:
        pass

    which_ffmpeg = shutil.which("ffmpeg")
    if which_ffmpeg:
        return which_ffmpeg

    # Common Windows paths
    candidates = [
        r"C:\ffmpeg-8.0-full_build\bin\ffmpeg.exe",
        r"C:\ffmpeg\bin\ffmpeg.exe",
    ]
    for c in candidates:
        if Path(c).exists():
            return c

    return None


def extract_frames_with_ffmpeg(
    ffmpeg_bin: str,
    video_path: Path,
    tmp_candidates_dir: Path,
    fps: float,
    start_time: float,
    end_time: Optional[float],
    max_image_size: int,
) -> List[Tuple[Path, float]]:
    """Fast candidate extraction using FFmpeg with hardware acceleration and error tolerance.
    Avoids OpenCV seek timeout on 8K / AV1 / HEVC streams.
    """
    tmp_candidates_dir.mkdir(parents=True, exist_ok=True)
    out_pattern = tmp_candidates_dir / "cand_%05d.png"

    # Scale down during decode to avoid 33MP memory bottlenecks if max_image_size is set
    vf_parts = [f"fps={fps}"]
    if max_image_size > 0:
        vf_parts.append(f"scale=min({max_image_size}\\,iw):min({max_image_size}\\,ih):force_original_aspect_ratio=decrease")

    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel", "warning",
        "-err_detect", "ignore_err",  # Tolerate partial fragments or unaligned OBUs
        "-hwaccel", "auto",           # GPU hardware decode (RTX 5050 NVDEC / D3D11VA)
    ]
    if start_time > 0:
        cmd.extend(["-ss", str(start_time)])
    if end_time is not None:
        cmd.extend(["-to", str(end_time)])

    cmd.extend([
        "-i", str(video_path),
        "-vf", ",".join(vf_parts),
        "-fps_mode", "passthrough",
        str(out_pattern),
    ])

    print(f"[FFmpeg] Running hardware-accelerated candidate extraction: {' '.join(cmd)}")
    t0 = time.time()
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 and not any(tmp_candidates_dir.glob("cand_*.png")):
        raise RuntimeError(f"FFmpeg extraction failed (code {res.returncode}): {res.stderr}")

    dt = time.time() - t0
    cand_files = sorted(tmp_candidates_dir.glob("cand_*.png"))
    print(f"[FFmpeg] Extracted {len(cand_files)} candidate frames in {dt:.2f}s.")

    # Associate approximate timestamp with each extracted candidate
    interval_sec = 1.0 / max(fps, 0.01)
    results: List[Tuple[Path, float]] = []
    for idx, fpath in enumerate(cand_files):
        t_sec = start_time + (idx * interval_sec)
        results.append((fpath, round(t_sec, 4)))

    return results


def extract_frames_agentic(
    video_path: Path | str,
    output_dir: Path | str,
    fps: float = 2.0,
    start_time: float = 0.0,
    end_time: Optional[float] = None,
    skip_still_frames: bool = True,
    still_threshold: float = 0.94,
    filter_blur: bool = True,
    blur_threshold: float = 60.0,
    max_image_size: int = 3840,
    camera_model: str = "AgenticGS Camera",
    ffmpeg_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract frames with adaptive still-frame rejection, blur filtering, and metadata preservation.
    Uses FFmpeg hardware acceleration to decode high-resolution / modern codecs (AV1, 8K)
    without OpenCV seek timeouts.
    """
    v_path = Path(video_path).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_bin = _resolve_ffmpeg_bin(ffmpeg_path)
    tmp_candidates_dir = out_dir / "_candidates"

    candidates: List[Tuple[Any, float]] = []

    if ffmpeg_bin:
        try:
            candidates = extract_frames_with_ffmpeg(
                ffmpeg_bin=ffmpeg_bin,
                video_path=v_path,
                tmp_candidates_dir=tmp_candidates_dir,
                fps=fps,
                start_time=start_time,
                end_time=end_time,
                max_image_size=max_image_size,
            )
        except Exception as e:
            print(f"[WARN] FFmpeg candidate extraction failed ({e}), falling back to OpenCV sequential...")
            candidates = []

    # OpenCV fallback: strictly sequential read (NO cap.set in loop to avoid 30s timeouts)
    if not candidates:
        cap = cv2.VideoCapture(str(v_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {v_path}")

        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        stream_duration = total_video_frames / video_fps if video_fps > 0 else 0.0

        if end_time is None or end_time > stream_duration:
            end_time = stream_duration

        frame_step = max(1, int(round(video_fps / max(fps, 0.1))))
        current_frame_no = 0

        # Seek once to start_time if start_time > 0
        if start_time > 0:
            start_frame_idx = int(round(start_time * video_fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame_idx)
            current_frame_no = start_frame_idx

        max_frames = int(round(end_time * video_fps))
        print(f"[OpenCV] Sequential extraction: step={frame_step} frames...")

        while current_frame_no <= max_frames:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            t_sec = current_frame_no / video_fps
            candidates.append((frame, round(t_sec, 4)))

            # Fast forward through intermediate frames using grab() without decoding
            for _ in range(frame_step - 1):
                if not cap.grab():
                    break
                current_frame_no += 1
            current_frame_no += 1

        cap.release()

    # -------------------------------------------------------------
    # Intelligence Filter Pass: Still & Blur Rejection, Velocity, EXIF
    # -------------------------------------------------------------
    accepted_records: List[Dict[str, Any]] = []
    skipped_still_count = 0
    skipped_blur_count = 0

    prev_accepted_gray: Optional[np.ndarray] = None
    last_accepted_t: Optional[float] = None
    saved_idx = 0

    print(f"[Agentic Intelligence] Filtering {len(candidates)} candidate frames...")

    # Clean out any old frame_*.png in out_dir before saving new set
    for old_frame in out_dir.glob("frame_*.png"):
        try:
            old_frame.unlink()
        except OSError:
            pass

    for cand_item, target_t in candidates:
        if isinstance(cand_item, Path):
            frame = cv2.imread(str(cand_item))
            if frame is None:
                continue
        else:
            frame = cand_item

        # Downscale if not already scaled
        h, w = frame.shape[:2]
        long_edge = max(h, w)
        if 0 < max_image_size < long_edge:
            scale = max_image_size / float(long_edge)
            new_w, new_h = int(round(w * scale)), int(round(h * scale))
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur_score = compute_laplacian_blur_score(gray)

        # 1. Motion Blur Filter Check
        if filter_blur and blur_score < blur_threshold:
            skipped_blur_count += 1
            continue

        # 2. Velocity-Aware Motion Profiling & Temporal Continuity Guardrail
        motion_state = "moving"
        velocity_px = 0.0
        similarity = 0.0
        mean_diff = 0.0

        time_since_last_sec = (target_t - last_accepted_t) if last_accepted_t is not None else 999.0

        if prev_accepted_gray is not None:
            similarity = compute_structural_similarity(gray, prev_accepted_gray)
            mean_diff = float(np.mean(np.abs(gray.astype(np.float32) - prev_accepted_gray.astype(np.float32))))
            velocity_px = compute_optical_velocity(prev_accepted_gray, gray)

            # Universal Stationary Check: detect repeated/non-moving frames across all video types
            # (e.g. vehicle waiting at signal/station, hovering drone, static pause)
            is_stationary = (velocity_px < 0.25 and similarity >= 0.94 and mean_diff < 6.0)

            # Drop repeated frames where camera has not moved (zero 3D baseline)
            if skip_still_frames and is_stationary:
                skipped_still_count += 1
                continue

            # Classify motion state for metadata
            if velocity_px < 1.5:
                motion_state = "slow_crawl"
            elif velocity_px > 25.0:
                motion_state = "fast_motion"

        # Accepted frame
        saved_idx += 1
        frame_filename = f"frame_{saved_idx:05d}.png"
        frame_path = out_dir / frame_filename

        save_frame_with_metadata(
            output_path=frame_path,
            bgr_image=frame,
            timestamp_sec=target_t,
            camera_model=camera_model,
        )

        prev_accepted_gray = gray
        last_accepted_t = target_t
        accepted_records.append({
            "index": saved_idx,
            "filename": frame_filename,
            "timestamp_sec": target_t,
            "width": frame.shape[1],
            "height": frame.shape[0],
            "blur_score": round(blur_score, 2),
            "velocity_px": round(velocity_px, 2),
            "motion_state": motion_state,
            "similarity_to_prev": round(similarity, 4) if prev_accepted_gray is not None else 0.0,
        })

    # Clean up temporary candidates directory
    if tmp_candidates_dir.exists():
        shutil.rmtree(tmp_candidates_dir, ignore_errors=True)

    manifest: Dict[str, Any] = {
        "total_targets_sampled": len(candidates),
        "accepted_frames_count": len(accepted_records),
        "skipped_still_frames": skipped_still_count,
        "skipped_blurry_frames": skipped_blur_count,
        "extraction_fps": fps,
        "start_time_sec": start_time,
        "end_time_sec": end_time,
        "frames": accepted_records,
    }

    with open(out_dir / "frame_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def run_stage_2(
    video_path: Path | str,
    output_dir: Path | str,
    fps: float = 2.0,
    start_time: float = 0.0,
    end_time: Optional[float] = None,
    skip_still_frames: bool = True,
    still_threshold: float = 0.94,
    filter_blur: bool = True,
    blur_threshold: float = 60.0,
    max_image_size: int = 3840,
    camera_model: str = "AgenticGS Camera",
    ffmpeg_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Entrypoint for Stage 2 execution."""
    return extract_frames_agentic(
        video_path=video_path,
        output_dir=output_dir,
        fps=fps,
        start_time=start_time,
        end_time=end_time,
        skip_still_frames=skip_still_frames,
        still_threshold=still_threshold,
        filter_blur=filter_blur,
        blur_threshold=blur_threshold,
        max_image_size=max_image_size,
        camera_model=camera_model,
        ffmpeg_path=ffmpeg_path,
    )
