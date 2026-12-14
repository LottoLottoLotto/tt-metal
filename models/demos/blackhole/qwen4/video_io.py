# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Safe, no-shell-out video decoding, pre-decode resource caps, remote-URL guard,
and content-hashed decoded-clip LRU cache for Qwen4-35B-A3B.

Guarantees:
  - Uses OpenCV (cv2, Apache-2.0) directly; NEVER shells out to ffmpeg/ffprobe.
  - Enforces file-size, duration, frame-count, per-frame pixel, and total decoded
    pixel caps BEFORE decoding any frame; violations raise ValueError (HTTP 400).
  - Rejects remote http(s):// URLs by default unless QWEN4_VIDEO_ALLOW_REMOTE_URLS=1
    or --allowed-media-domains is explicitly configured.
  - Caches decoded RGB frames + metadata by (sha256(raw_bytes), fps, num_frames,
    min_frames, max_frames) so a re-sent clip in a follow-up turn performs 0 decodes.
  - Matches upstream Qwen3VLVideoProcessor.sample_frames exactly (incl. odd frame
    counts, missing fps metadata -> 24.0, VFR/unknown frame counts, 1-frame clips).
"""
from __future__ import annotations

import base64
import hashlib
import math
import os
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

UPSTREAM_DEFAULT_VIDEO_MIN_PIXELS = 4096
UPSTREAM_DEFAULT_VIDEO_MAX_PIXELS = 25165824  # 24,576 * 32^2 (~24K tokens)
UPSTREAM_DEFAULT_VIDEO_FPS = 2.0
UPSTREAM_DEFAULT_MIN_FRAMES = 4
UPSTREAM_DEFAULT_MAX_FRAMES = 768


@dataclass(frozen=True)
class Qwen4VideoLimits:
    allow_remote_urls: bool
    max_bytes: int
    max_duration_s: float
    max_frames: int
    min_frames: int
    max_frame_pixels: int
    max_decoded_pixels: int
    decode_timeout_s: float
    default_fps: float
    default_min_pixels: int
    default_max_pixels: int
    decode_cache_max_bytes: int


def get_video_limits() -> Qwen4VideoLimits:
    return Qwen4VideoLimits(
        allow_remote_urls=(os.environ.get("QWEN4_VIDEO_ALLOW_REMOTE_URLS", "0") == "1"),
        max_bytes=int(os.environ.get("QWEN4_VIDEO_MAX_BYTES", str(64 * 1024 * 1024))),
        max_duration_s=float(os.environ.get("QWEN4_VIDEO_MAX_DURATION_S", "300.0")),
        max_frames=int(os.environ.get("QWEN4_VIDEO_MAX_FRAMES", "600")),
        min_frames=int(os.environ.get("QWEN4_VIDEO_MIN_FRAMES", str(UPSTREAM_DEFAULT_MIN_FRAMES))),
        max_frame_pixels=int(os.environ.get("QWEN4_VIDEO_MAX_FRAME_PIXELS", str(4096 * 2160))),
        max_decoded_pixels=int(
            os.environ.get("QWEN4_VIDEO_MAX_DECODED_PIXELS", str(600 * 1920 * 1080))
        ),
        decode_timeout_s=float(os.environ.get("QWEN4_VIDEO_DECODE_TIMEOUT_S", "15.0")),
        default_fps=float(os.environ.get("QWEN4_VIDEO_FPS", str(UPSTREAM_DEFAULT_VIDEO_FPS))),
        default_min_pixels=int(
            os.environ.get("QWEN4_VIDEO_MIN_PIXELS", str(UPSTREAM_DEFAULT_VIDEO_MIN_PIXELS))
        ),
        default_max_pixels=int(
            os.environ.get("QWEN4_VIDEO_MAX_PIXELS", str(UPSTREAM_DEFAULT_VIDEO_MAX_PIXELS))
        ),
        decode_cache_max_bytes=int(
            os.environ.get("QWEN4_VIDEO_DECODE_CACHE_BYTES", str(192 * 1024 * 1024))
        ),
    )


def max_video_pixels_for_context(max_model_len: int) -> int:
    """Hard upper cap on total video pixel budget tied to max_model_len.

    Each merged video token consumes patch_size^2 * merge_size^2 * temporal_patch_size
    = 16^2 * 2^2 * 2 = 2,048 pixels. Reserve 4,096 tokens for text/timestamps/generation.
    """
    usable_tokens = max(1024, int(max_model_len) - 4096)
    return usable_tokens * 2048


def validate_video_pixel_budget(
    min_pixels: int | None,
    max_pixels: int | None,
    *,
    max_model_len: int,
) -> tuple[int, int]:
    limits = get_video_limits()
    lo = limits.default_min_pixels if min_pixels is None else int(min_pixels)
    hi = limits.default_max_pixels if max_pixels is None else int(max_pixels)
    if lo < 1024:
        raise ValueError(f"video min_pixels={lo} must be >= 1024")
    if hi < lo:
        raise ValueError(f"video max_pixels={hi} must be >= min_pixels={lo}")
    cap = max_video_pixels_for_context(max_model_len)
    if hi > cap:
        raise ValueError(
            f"video max_pixels={hi} exceeds context cap {cap} for max_model_len={max_model_len} "
            f"(~{cap // 2048} video tokens max)"
        )
    return lo, hi


def _sample_frame_indices(
    total_num_frames: int,
    raw_fps: float | None,
    *,
    num_frames: int | None,
    fps: float | None,
    min_frames: int,
    max_frames: int,
) -> tuple[np.ndarray, float]:
    """Exact upstream Qwen3VLVideoProcessor.sample_frames math."""
    eff_fps = 24.0 if (raw_fps is None or raw_fps <= 0.0) else float(raw_fps)
    if num_frames is not None and int(num_frames) > 0:
        n = min(int(num_frames), int(total_num_frames))
    else:
        target_fps = UPSTREAM_DEFAULT_VIDEO_FPS if fps is None else float(fps)
        if target_fps <= 0.0:
            raise ValueError(f"Invalid video fps={target_fps}; must be > 0")
        n = int(total_num_frames / eff_fps * target_fps)
        n = min(max(n, int(min_frames)), int(max_frames), int(total_num_frames))
    n = max(1, min(n, int(total_num_frames)))
    indices = np.linspace(0, total_num_frames - 1, n).round().astype(int)
    return indices, eff_fps


class _DecodedVideoLRU:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: OrderedDict[tuple, tuple[npt.NDArray, dict[str, Any], int]] = OrderedDict()
        self._cur_bytes = 0
        self.stats = {
            "decodes": 0,
            "decode_cache_hits": 0,
            "total_decode_ms": 0.0,
            "rejections": 0,
        }

    def get(self, key: tuple) -> tuple[npt.NDArray, dict[str, Any]] | None:
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                return None
            self._items.move_to_end(key)
            self.stats["decode_cache_hits"] += 1
            frames, meta, _ = entry
            return frames, dict(meta)

    def put(self, key: tuple, frames: npt.NDArray, meta: dict[str, Any], max_bytes: int) -> None:
        nbytes = int(frames.nbytes)
        if max_bytes <= 0 or nbytes > max_bytes:
            return
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self._cur_bytes -= old[2]
            self._items[key] = (frames, dict(meta), nbytes)
            self._cur_bytes += nbytes
            while self._cur_bytes > max_bytes and self._items:
                _, evicted = self._items.popitem(last=False)
                self._cur_bytes -= evicted[2]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._cur_bytes = 0


DECODE_CACHE = _DecodedVideoLRU()


def decode_video_bytes_safe(
    data: bytes,
    *,
    num_frames: int = -1,
    fps: float | None = None,
    limits: Qwen4VideoLimits | None = None,
) -> tuple[npt.NDArray, dict[str, Any]]:
    """Decode encoded video bytes safely with OpenCV (no shelling out) and pre-decode caps."""
    import cv2

    lim = limits or get_video_limits()
    if not isinstance(data, (bytes, bytearray, memoryview)) or len(data) == 0:
        DECODE_CACHE.stats["rejections"] += 1
        raise ValueError("Empty video payload")
    if len(data) > lim.max_bytes:
        DECODE_CACHE.stats["rejections"] += 1
        raise ValueError(
            f"Video payload size {len(data)} bytes exceeds limit {lim.max_bytes} bytes"
        )

    eff_num_frames = int(num_frames) if (num_frames is not None and int(num_frames) > 0) else None
    eff_target_fps = None if eff_num_frames is not None else (lim.default_fps if fps is None else float(fps))
    if eff_target_fps is not None and (not math.isfinite(eff_target_fps) or eff_target_fps <= 0.0):
        DECODE_CACHE.stats["rejections"] += 1
        raise ValueError(f"Invalid video fps={eff_target_fps}")
    if eff_num_frames is not None and eff_num_frames > lim.max_frames:
        DECODE_CACHE.stats["rejections"] += 1
        raise ValueError(
            f"Requested num_frames={eff_num_frames} exceeds limit {lim.max_frames}"
        )

    raw_sha = hashlib.sha256(data).hexdigest()
    cache_key = (raw_sha, eff_num_frames, eff_target_fps, lim.min_frames, lim.max_frames)
    cached = DECODE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    t0 = time.perf_counter()
    deadline = t0 + lim.decode_timeout_s
    tmp_path = None
    cap = None
    try:
        # Use /dev/shm if writable to avoid disk churn, fallback to system tempdir
        tmp_dir = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
        with tempfile.NamedTemporaryFile(prefix="qwen4_vid_", suffix=".bin", dir=tmp_dir, delete=False) as tf:
            tf.write(data)
            tmp_path = tf.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            DECODE_CACHE.stats["rejections"] += 1
            raise ValueError("Failed to open video container (unsupported or corrupted stream)")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_count = int(round(float(cap.get(cv2.CAP_PROP_FRAME_COUNT))))
        raw_fps_val = float(cap.get(cv2.CAP_PROP_FPS))
        raw_fps: float | None = (
            raw_fps_val
            if (math.isfinite(raw_fps_val) and 0.1 <= raw_fps_val <= 1000.0)
            else None
        )

        if width <= 0 or height <= 0:
            DECODE_CACHE.stats["rejections"] += 1
            raise ValueError(f"Invalid video frame dimensions: {width}x{height}")
        if width * height > lim.max_frame_pixels:
            DECODE_CACHE.stats["rejections"] += 1
            raise ValueError(
                f"Video frame resolution {width}x{height} ({width * height} px) exceeds "
                f"per-frame limit {lim.max_frame_pixels} px"
            )

        eff_fps = 24.0 if raw_fps is None else raw_fps
        # Handle containers with missing/unknown CAP_PROP_FRAME_COUNT (e.g. VFR WebM/MKV)
        # by doing a lightweight grab-only scan (no pixel decode) bounded by max_duration_s.
        if raw_count <= 0:
            max_grab = int(math.ceil(lim.max_duration_s * max(eff_fps, 60.0))) + 1
            counted = 0
            while cap.grab():
                counted += 1
                if counted > max_grab:
                    DECODE_CACHE.stats["rejections"] += 1
                    raise ValueError(
                        f"Video stream exceeds max duration cap ({lim.max_duration_s:.1f}s)"
                    )
                if (counted & 127) == 0 and time.perf_counter() > deadline:
                    DECODE_CACHE.stats["rejections"] += 1
                    raise ValueError(f"Video header scan timed out after {lim.decode_timeout_s:.1f}s")
            if counted <= 0:
                DECODE_CACHE.stats["rejections"] += 1
                raise ValueError("Video stream contains 0 readable frames")
            total_frames = counted
            cap.release()
            cap = cv2.VideoCapture(tmp_path)
            if not cap.isOpened():
                DECODE_CACHE.stats["rejections"] += 1
                raise ValueError("Failed to reopen video container after VFR frame count")
        else:
            total_frames = raw_count

        duration_s = float(total_frames) / eff_fps
        if duration_s > lim.max_duration_s + 1e-3:
            DECODE_CACHE.stats["rejections"] += 1
            raise ValueError(
                f"Video duration {duration_s:.1f}s exceeds limit {lim.max_duration_s:.1f}s"
            )

        # Compute exact sampled indices BEFORE decoding any pixel data.
        # Note: upstream max_frames is clamped by lim.max_frames.
        if eff_num_frames is None:
            raw_wanted = int(total_frames / eff_fps * (eff_target_fps or lim.default_fps))
            if raw_wanted > lim.max_frames:
                DECODE_CACHE.stats["rejections"] += 1
                raise ValueError(
                    f"Video would sample {raw_wanted} frames at fps={eff_target_fps}, "
                    f"exceeding max_frames={lim.max_frames}"
                )
        indices, _ = _sample_frame_indices(
            total_frames,
            raw_fps,
            num_frames=eff_num_frames,
            fps=eff_target_fps,
            min_frames=lim.min_frames,
            max_frames=lim.max_frames,
        )
        n_sampled = int(len(indices))
        if n_sampled > lim.max_frames:
            DECODE_CACHE.stats["rejections"] += 1
            raise ValueError(
                f"Sampled frame count {n_sampled} exceeds limit {lim.max_frames}"
            )
        decoded_pixels = n_sampled * width * height
        if decoded_pixels > lim.max_decoded_pixels:
            DECODE_CACHE.stats["rejections"] += 1
            raise ValueError(
                f"Decoded pixel total {decoded_pixels} ({n_sampled} frames x {width}x{height}) "
                f"exceeds limit {lim.max_decoded_pixels}"
            )

        # Decode only the sampled frames via sequential grab + selective retrieve.
        target_counts: dict[int, int] = {}
        for idx in indices.tolist():
            target_counts[idx] = target_counts.get(idx, 0) + 1
        max_target = int(indices[-1])

        frames_out: list[npt.NDArray] = []
        valid_indices: list[int] = []
        last_good: npt.NDArray | None = None
        cur_idx = 0
        while cur_idx <= max_target:
            if (cur_idx & 31) == 0 and time.perf_counter() > deadline:
                DECODE_CACHE.stats["rejections"] += 1
                raise ValueError(f"Video decode timed out after {lim.decode_timeout_s:.1f}s")
            grabbed = cap.grab()
            if not grabbed:
                break
            cnt = target_counts.get(cur_idx, 0)
            if cnt > 0:
                ok, bgr = cap.retrieve()
                if ok and bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    last_good = rgb
                    for _ in range(cnt):
                        frames_out.append(rgb)
                        valid_indices.append(cur_idx)
                elif last_good is not None:
                    for _ in range(cnt):
                        frames_out.append(last_good)
                        valid_indices.append(cur_idx)
            cur_idx += 1

        # If VFR container ended slightly earlier than header CAP_PROP_FRAME_COUNT,
        # pad remaining tail targets with last_good so count stays consistent.
        if not frames_out:
            DECODE_CACHE.stats["rejections"] += 1
            raise ValueError("Failed to decode any frames from video stream")
        if len(frames_out) < n_sampled and last_good is not None:
            actual_last_idx = max(0, cur_idx - 1)
            while len(frames_out) < n_sampled:
                frames_out.append(last_good)
                valid_indices.append(actual_last_idx)
        # Upstream Qwen3VL smart_resize requires num_frames >= temporal_patch_size (2).
        if len(frames_out) == 1:
            frames_out.append(frames_out[0])
            valid_indices.append(valid_indices[0])

        frames_arr = np.stack(frames_out, axis=0)
        actual_total = max(total_frames, cur_idx) if cur_idx > 0 else total_frames
        metadata: dict[str, Any] = {
            "total_num_frames": int(actual_total),
            "fps": raw_fps,  # None if missing -> processor defaults to 24.0 identically to upstream
            "duration": float(actual_total) / eff_fps,
            "video_backend": "qwen4_safe",
            "frames_indices": valid_indices,
            "do_sample_frames": False,
            "video_sha256": raw_sha,
        }
        dt_ms = (time.perf_counter() - t0) * 1000.0
        DECODE_CACHE.stats["decodes"] += 1
        DECODE_CACHE.stats["total_decode_ms"] += dt_ms
        DECODE_CACHE.put(cache_key, frames_arr, metadata, lim.decode_cache_max_bytes)
        return frames_arr, metadata
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


_HOOKS_INSTALLED = False


def install_video_safety_hooks() -> None:
    """Register qwen4_safe VideoLoader and install pre-decode size & remote-URL guards."""
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return
    _HOOKS_INSTALLED = True

    from vllm.multimodal.media.connector import MediaConnector
    from vllm.multimodal.media.video import VideoMediaIO
    from vllm.multimodal.video import VIDEO_LOADER_REGISTRY, VideoLoader

    @VIDEO_LOADER_REGISTRY.register("qwen4_safe")
    class Qwen4SafeVideoLoader(VideoLoader):
        @classmethod
        def load_bytes(
            cls, data: bytes, num_frames: int = -1, **kwargs
        ) -> tuple[npt.NDArray, dict[str, Any]]:
            fps = kwargs.get("fps", None)
            return decode_video_bytes_safe(data, num_frames=num_frames, fps=fps)

    # Pre-read file size check on VideoMediaIO.load_file
    _orig_load_file = VideoMediaIO.load_file

    def _safe_load_file(self, filepath: Path):
        lim = get_video_limits()
        try:
            st_size = filepath.stat().st_size
        except OSError as exc:
            raise ValueError(f"Cannot access video file {filepath}: {exc}") from exc
        if st_size > lim.max_bytes:
            DECODE_CACHE.stats["rejections"] += 1
            raise ValueError(
                f"Video file size {st_size} bytes exceeds limit {lim.max_bytes} bytes"
            )
        return _orig_load_file(self, filepath)

    VideoMediaIO.load_file = _safe_load_file

    # Pre-decode base64 size check on VideoMediaIO.load_base64
    _orig_load_b64 = VideoMediaIO.load_base64

    def _safe_load_b64(self, media_type: str, data: str):
        lim = get_video_limits()
        est_bytes = (len(data) * 3) // 4
        if est_bytes > lim.max_bytes + 64:
            DECODE_CACHE.stats["rejections"] += 1
            raise ValueError(
                f"Base64 video payload (~{est_bytes} bytes) exceeds limit {lim.max_bytes} bytes"
            )
        try:
            return _orig_load_b64(self, media_type, data)
        except ValueError:
            raise
        except Exception as exc:
            DECODE_CACHE.stats["rejections"] += 1
            raise ValueError(f"Invalid video data URL: {exc}") from exc

    VideoMediaIO.load_base64 = _safe_load_b64

    # Default-off remote http(s):// guard on MediaConnector
    _orig_assert_domain = MediaConnector._assert_url_in_allowed_media_domains

    def _safe_assert_domain(self, url_spec):
        if (
            os.environ.get("QWEN4_VIDEO", "0") == "1"
            and os.environ.get("QWEN4_VIDEO_ALLOW_REMOTE_URLS", "0") != "1"
            and not self.allowed_media_domains
        ):
            DECODE_CACHE.stats["rejections"] += 1
            raise ValueError(
                "Remote http(s):// media URLs are disabled by default; send inline data: URLs "
                "or enable via QWEN4_VIDEO_ALLOW_REMOTE_URLS=1 / --allowed-media-domains."
            )
        return _orig_assert_domain(self, url_spec)

    MediaConnector._assert_url_in_allowed_media_domains = _safe_assert_domain
