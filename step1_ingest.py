from __future__ import annotations
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, Optional
import cv2


def parse_timestamp_to_seconds(ts: Optional[str | float | int]) -> Optional[float]:
    """Converts 'HH:MM:SS', 'MM:SS', or raw seconds string/number into float seconds."""
    if ts is None:
        return None
    if isinstance(ts, (int, float)):
        return float(ts)

    ts_str = str(ts).strip()
    if not ts_str:
        return None

    parts = ts_str.split(":")
    try:
        if len(parts) == 3:
            return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
        elif len(parts) == 2:
            return float(parts[0]) * 60 + float(parts[1])
        else:
            return float(parts[0])
    except ValueError:
        raise ValueError(f"Invalid timestamp format: '{ts}'. Expected HH:MM:SS or seconds.")


def probe_video(
    video_path: Path | str,
    ffprobe_path: str = "ffprobe",
    start_time: Optional[str | float] = None,
    end_time: Optional[str | float] = None,
) -> Dict[str, Any]:
    """Extract comprehensive video metadata using ffprobe with OpenCV fallback."""
    v_path = Path(video_path).resolve()
    if not v_path.exists():
        raise FileNotFoundError(f"Input video file does not exist: {v_path}")

    meta: Dict[str, Any] = {
        "file_name": v_path.name,
        "file_path": str(v_path),
        "file_size_mb": round(v_path.stat().st_size / (1024 * 1024), 2),
    }

    # Attempt ffprobe first for rich stream metadata
    ffprobe_success = False
    p_ffprobe = Path(ffprobe_path)
    cmd_ffprobe = str(p_ffprobe) if p_ffprobe.exists() else "ffprobe"

    try:
        cmd = [
            cmd_ffprobe,
            "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(v_path),
        ]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        probe_data = json.loads(result.stdout)

        v_stream = next((s for s in probe_data.get("streams", []) if s.get("codec_type") == "video"), None)
        format_data = probe_data.get("format", {})

        if v_stream:
            meta["width"] = int(v_stream.get("width", 0))
            meta["height"] = int(v_stream.get("height", 0))
            meta["codec"] = v_stream.get("codec_name")
            meta["pix_fmt"] = v_stream.get("pix_fmt")

            # Parse FPS (e.g. "30/1" or "60000/1001")
            fps_str = v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate", "30/1")
            if "/" in fps_str:
                num, den = map(float, fps_str.split("/"))
                meta["fps"] = round(num / den, 3) if den != 0 else 30.0
            else:
                meta["fps"] = float(fps_str)

            meta["stream_duration"] = float(v_stream.get("duration", format_data.get("duration", 0.0)))
            meta["nb_frames"] = int(v_stream.get("nb_frames", 0))
            meta["tags"] = v_stream.get("tags", {})
            meta["format_tags"] = format_data.get("tags", {})
            ffprobe_success = True
    except Exception:
        pass

    # OpenCV fallback if ffprobe fails or stream info incomplete
    if not ffprobe_success or meta.get("width", 0) == 0:
        cap = cv2.VideoCapture(str(v_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file with OpenCV: {v_path}")

        meta["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        meta["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        meta["fps"] = round(cap.get(cv2.CAP_PROP_FPS), 3)
        meta["nb_frames"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if meta["fps"] > 0:
            meta["stream_duration"] = round(meta["nb_frames"] / meta["fps"], 3)
        else:
            meta["stream_duration"] = 0.0
        cap.release()

    # Process start_time and end_time clipping
    raw_duration = meta.get("stream_duration", 0.0)
    t_start = parse_timestamp_to_seconds(start_time) or 0.0
    t_end = parse_timestamp_to_seconds(end_time) or raw_duration

    if t_start < 0:
        t_start = 0.0
    if t_end > raw_duration and raw_duration > 0:
        t_end = raw_duration
    if t_end <= t_start:
        raise ValueError(f"Clipping range invalid: start_time ({t_start}s) >= end_time ({t_end}s)")

    meta["clipped_start_sec"] = round(t_start, 3)
    meta["clipped_end_sec"] = round(t_end, 3)
    meta["clipped_duration_sec"] = round(t_end - t_start, 3)

    # Disk space check on drive
    total, used, free = shutil.disk_usage(v_path.anchor)
    meta["disk_free_gb"] = round(free / (1024**3), 2)

    return meta


def run_stage_1(
    video_path: Path | str,
    output_dir: Path | str,
    ffprobe_path: str = "ffprobe",
    start_time: Optional[str | float] = None,
    end_time: Optional[str | float] = None,
) -> Dict[str, Any]:
    """Execute Stage 1: Video Ingestion & Telemetry Inspection."""
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = probe_video(
        video_path=video_path,
        ffprobe_path=ffprobe_path,
        start_time=start_time,
        end_time=end_time,
    )

    out_file = out_dir / "video_info.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return meta

