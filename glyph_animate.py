#!/usr/bin/env python3
"""
Glyph Video Animator — Moteur 3D GPU (OpenGL 4.6 + NVENC) + IA Profondeur 3D
Transforme n'importe quelle image ou vidéo en animation 3D plein écran de glyphes lumineux.

Fonctionnalités :
  - Rendu 3D matériel sur GPU (NVIDIA Quadro / OpenGL 4.6 + Bloom HDR GLSL)
  - Encodage vidéo matériel FFmpeg h264_nvenc (fallback automatique libx264)
  - Profondeur 3D par IA (Depth Anything V2 Small ONNX) + normales 3D réelles
  - Détection automatique du sujet / suppression intelligente du fond
  - Fallback CPU NumPy transparent si aucun GPU n'est disponible
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".gif", ".m4v"}

GLYPH_RAMP = " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"

DIR_GLYPHS = {
    "v": [GLYPH_RAMP.index(c) for c in "|I!l1" if c in GLYPH_RAMP],
    "h": [GLYPH_RAMP.index(c) for c in "-_~" if c in GLYPH_RAMP],
    "d1": [GLYPH_RAMP.index(c) for c in "/r" if c in GLYPH_RAMP],
    "d2": [GLYPH_RAMP.index(c) for c in "\\v" if c in GLYPH_RAMP],
}

HUD_PHASES = [
    {"end": 0.32, "status": "construction 3D"},
    {"end": 0.52, "status": "sculptage des glyphes"},
    {"end": 0.74, "status": "orbite 3D & lumière"},
    {"end": 1.01, "status": "dissolution 3D"},
]

BUILD_MODE_MAP = {"smart": 0, "swirl": 1, "scan": 2}


def smoothstep(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray | float:
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def find_monospace_font() -> Optional[str]:
    candidates = [
        "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Regular.ttf",
        "/usr/share/fonts/TTF/JetBrainsMono-Regular.ttf",
        "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/ubuntu/UbuntuMono-R.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Monaco.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    if shutil.which("fc-match"):
        for query in ["JetBrainsMono:style=Regular", "DejaVu Sans Mono", "monospace"]:
            try:
                out = subprocess.check_output(
                    ["fc-match", "-f", "%{file}", query],
                    stderr=subprocess.DEVNULL,
                    text=True,
                ).strip()
                if out and os.path.isfile(out):
                    return out
            except Exception:
                pass
    return None


def load_font(font_path: Optional[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_path:
        try:
            return ImageFont.truetype(font_path, size)
        except Exception:
            pass
    return ImageFont.load_default()


def build_glyph_atlas(font_path: Optional[str], cell_w: int, cell_h: int) -> np.ndarray:
    """Pré-rend tous les glyphes de GLYPH_RAMP dans un tableau float32 (N, cell_h, cell_w)."""
    # Pour le GPU, on rend l'atlas en haute résolution (au moins 16x24) pour une netteté 3D parfaite
    aw = max(cell_w, 16)
    ah = max(cell_h, 24)
    atlas = np.zeros((len(GLYPH_RAMP), ah, aw), dtype=np.float32)
    font_2x = load_font(font_path, max(14, int(ah * 1.80)))

    for i, ch in enumerate(GLYPH_RAMP):
        if ch == " ":
            continue
        img = Image.new("L", (aw * 2, ah * 2), 0)
        draw = ImageDraw.Draw(img)
        bbox = draw.textbbox((0, 0), ch, font=font_2x)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        ox = (aw * 2 - tw) / 2.0 - bbox[0]
        oy = (ah * 2 - th) / 2.0 - bbox[1]
        draw.text((ox, oy), ch, fill=255, font=font_2x)
        small = img.resize((aw, ah), Image.Resampling.LANCZOS)
        arr = np.asarray(small, dtype=np.float32) / 255.0
        atlas[i] = np.clip(arr * 1.65, 0.0, 1.0)
    return atlas


def build_cpu_atlas(font_path: Optional[str], cell_w: int, cell_h: int) -> np.ndarray:
    atlas = np.zeros((len(GLYPH_RAMP), cell_h, cell_w), dtype=np.float32)
    font_2x = load_font(font_path, max(10, int(cell_h * 1.85)))
    for i, ch in enumerate(GLYPH_RAMP):
        if ch == " ":
            continue
        img = Image.new("L", (cell_w * 2, cell_h * 2), 0)
        draw = ImageDraw.Draw(img)
        bbox = draw.textbbox((0, 0), ch, font=font_2x)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        ox = (cell_w * 2 - tw) / 2.0 - bbox[0]
        oy = (cell_h * 2 - th) / 2.0 - bbox[1]
        draw.text((ox, oy), ch, fill=255, font=font_2x)
        small = img.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        arr = np.asarray(small, dtype=np.float32) / 255.0
        atlas[i] = np.clip(arr * 1.65, 0.0, 1.0)
    return atlas


def fit_frame_to_viewport(img: Image.Image, vw: int, vh: int, padding: float = 0.06) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)
    rgba = img.convert("RGBA") if has_alpha else img.convert("RGB")

    max_w = int(vw * (1.0 - 2 * padding))
    max_h = int(vh * (1.0 - 2 * padding))
    iw, ih = rgba.size
    scale = min(max_w / max(iw, 1), max_h / max(ih, 1))
    nw = max(1, int(iw * scale))
    nh = max(1, int(ih * scale))
    resized = rgba.resize((nw, nh), Image.Resampling.LANCZOS)

    ox = (vw - nw) // 2
    oy = (vh - nh) // 2

    if has_alpha:
        canvas_rgba = Image.new("RGBA", (vw, vh), (0, 0, 0, 0))
        canvas_rgba.paste(resized, (ox, oy))
        arr = np.asarray(canvas_rgba, dtype=np.uint8)
        rgb = arr[..., :3]
        alpha = arr[..., 3].astype(np.float32) / 255.0
        if float(alpha.min()) < 0.95:
            return rgb, alpha
        return rgb, None

    canvas = Image.new("RGB", (vw, vh), (0, 0, 0))
    canvas.paste(resized, (ox, oy))
    return np.asarray(canvas, dtype=np.uint8), None


def gaussian_blur_2d(arr: np.ndarray, radius: float) -> np.ndarray:
    u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    blurred = Image.fromarray(u8, mode="L").filter(ImageFilter.GaussianBlur(radius=radius))
    return np.asarray(blurred, dtype=np.float32) / 255.0


def sobel_gradients(luma: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p = np.pad(luma, 1, mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    )
    mag = np.sqrt(gx * gx + gy * gy)
    mag_norm = np.clip(mag / (np.percentile(mag, 98) + 1e-5), 0.0, 1.0).astype(np.float32)
    angle = np.arctan2(gy, gx).astype(np.float32)
    return gx.astype(np.float32), gy.astype(np.float32), mag_norm, angle


def analyze_frame_intelligence(
    rgb_grid: np.ndarray,
    alpha_grid: Optional[np.ndarray],
    auto_bg: bool,
    threshold: float,
    ai_depth_map: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    gh, gw, _ = rgb_grid.shape
    luma = (
        0.2126 * rgb_grid[..., 0]
        + 0.7152 * rgb_grid[..., 1]
        + 0.0722 * rgb_grid[..., 2]
    ) / 255.0

    gx, gy, edge_mag, edge_angle = sobel_gradients(luma)

    # 1. Isolation intelligente du sujet
    if alpha_grid is not None:
        subject_mask = alpha_grid > 0.12
    elif auto_bg:
        border_pixels = np.concatenate([
            rgb_grid[0, :, :],
            rgb_grid[-1, :, :],
            rgb_grid[:, 0, :],
            rgb_grid[:, -1, :],
        ], axis=0)
        bg_color = np.median(border_pixels, axis=0)
        bg_spread = float(np.median(np.linalg.norm(border_pixels - bg_color, axis=-1)))

        diff = rgb_grid - bg_color[None, None, :]
        color_dist = np.sqrt(
            0.30 * diff[..., 0] ** 2 + 0.59 * diff[..., 1] ** 2 + 0.11 * diff[..., 2] ** 2
        )

        if bg_spread < 42.0:
            tol = max(24.0, bg_spread * 2.2 + threshold * 1.1)
            bg_candidate = (color_dist < tol) & (edge_mag < 0.32)

            bg_mask = np.zeros((gh, gw), dtype=bool)
            bg_mask[0, :] = bg_candidate[0, :]
            bg_mask[-1, :] = bg_candidate[-1, :]
            bg_mask[:, 0] = bg_candidate[:, 0]
            bg_mask[:, -1] = bg_candidate[:, -1]

            for _ in range(max(gh, gw)):
                dil = bg_mask.copy()
                dil[1:, :] |= bg_mask[:-1, :]
                dil[:-1, :] |= bg_mask[1:, :]
                dil[:, 1:] |= bg_mask[:, :-1]
                dil[:, :-1] |= bg_mask[:, 1:]
                next_mask = dil & bg_candidate
                if np.array_equal(next_mask, bg_mask):
                    break
                bg_mask = next_mask

            subject_mask = ~bg_mask
            if subject_mask.mean() < 0.04:
                subject_mask = luma > (threshold / 255.0)
        else:
            subject_mask = luma > (threshold / 255.0)
    else:
        subject_mask = luma > (threshold / 255.0)

    mask_f = subject_mask.astype(np.float32)
    if subject_mask.any() and float(luma[subject_mask].mean()) < 0.28:
        luma_render = np.where(subject_mask, np.clip(1.0 - luma * 0.75, 0.25, 1.0), 0.0).astype(np.float32)
    else:
        luma_render = luma

    # 2. Saillance + Profondeur 3D (IA si disponible, sinon heuristique)
    luma_smooth = gaussian_blur_2d(luma_render, radius=4.0)
    local_contrast = np.abs(luma_render - luma_smooth)
    c_max = rgb_grid.max(axis=-1) / 255.0
    c_min = rgb_grid.min(axis=-1) / 255.0
    sat = (c_max - c_min) / (c_max + 1e-4)
    saliency = np.clip(edge_mag * 0.55 + local_contrast * 1.4 + sat * 0.35, 0.0, 1.0).astype(np.float32)

    interior_dist = gaussian_blur_2d(mask_f, radius=6.0)
    if ai_depth_map is not None:
        # Normaliser la profondeur IA uniquement sur le sujet pour maximiser le relief utile
        if subject_mask.any():
            d_sub = ai_depth_map[subject_mask]
            lo, hi = float(np.percentile(d_sub, 3)), float(np.percentile(d_sub, 97))
            depth = np.clip((ai_depth_map - lo) / max(hi - lo, 1e-4), 0.0, 1.0).astype(np.float32)
        else:
            depth = ai_depth_map
        # Adoucir légèrement pour éviter les artefacts de marche d'escalier en 3D
        depth = gaussian_blur_2d(depth, radius=1.2)
    else:
        depth = gaussian_blur_2d(
            np.clip(interior_dist * 0.65 + luma_render * 0.25 + saliency * 0.20, 0.0, 1.0),
            radius=3.0,
        )

    # Normales 3D à partir du champ de profondeur
    from depth_ai import depth_to_normals_3d
    nx3, ny3, nz3 = depth_to_normals_3d(depth, strength=3.4)

    # Glyphes directionnels sur les contours
    tang = (edge_angle + np.pi / 2.0) % np.pi
    dir_idx = np.zeros((gh, gw), dtype=np.int32)
    dir_idx[(tang < np.pi / 8) | (tang >= 7 * np.pi / 8)] = DIR_GLYPHS["h"][0]
    dir_idx[(tang >= np.pi / 8) & (tang < 3 * np.pi / 8)] = DIR_GLYPHS["d1"][0]
    dir_idx[(tang >= 3 * np.pi / 8) & (tang < 5 * np.pi / 8)] = DIR_GLYPHS["v"][0]
    dir_idx[(tang >= 5 * np.pi / 8) & (tang < 7 * np.pi / 8)] = DIR_GLYPHS["d2"][0]

    # Centre de masse
    yy, xx = np.meshgrid(np.linspace(0, 1, gh), np.linspace(0, 1, gw), indexing="ij")
    if subject_mask.any():
        cy = float(yy[subject_mask].mean())
        cx = float(xx[subject_mask].mean())
        y_min = float(yy[subject_mask].min())
        y_max = float(yy[subject_mask].max())
    else:
        cx, cy, y_min, y_max = 0.5, 0.5, 0.0, 1.0

    y_rel_bottom = np.clip((y_max - yy) / max(y_max - y_min, 1e-4), 0.0, 1.0).astype(np.float32)
    dist_com = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2).astype(np.float32)
    dist_com /= max(float(dist_com.max()), 1e-4)

    return {
        "mask": subject_mask,
        "luma": luma_render,
        "edge_mag": edge_mag,
        "dir_idx": dir_idx,
        "saliency": saliency,
        "depth": depth,
        "nx3": nx3,
        "ny3": ny3,
        "nz3": nz3,
        "y_rel_bottom": y_rel_bottom,
        "dist_com": dist_com,
    }


def probe_video(path: Path) -> Tuple[float, float, bool]:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration:stream=codec_type,r_frame_rate",
        "-of", "json", str(path),
    ]
    out = subprocess.check_output(cmd, text=True)
    data = json.loads(out)
    duration = float(data.get("format", {}).get("duration", 10.0) or 10.0)
    fps = 30.0
    has_audio = False
    for st in data.get("streams", []):
        if st.get("codec_type") == "video":
            fr = st.get("r_frame_rate", "30/1")
            if "/" in fr:
                num, den = fr.split("/")
                if float(den) > 0:
                    fps = float(num) / float(den)
        elif st.get("codec_type") == "audio":
            has_audio = True
    return duration, fps, has_audio


def has_nvenc_encoder() -> bool:
    """Vérifie si FFmpeg peut effectivement utiliser h264_nvenc sur le GPU."""
    try:
        res = subprocess.run(
            [
                "ffmpeg", "-v", "error",
                "-f", "lavfi", "-i", "color=black:s=64x64:d=0.04",
                "-frames:v", "1",
                "-c:v", "h264_nvenc",
                "-f", "null", "-",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return res.returncode == 0
    except Exception:
        return False


def detect_gpu_info() -> Dict[str, str | bool]:
    info: Dict[str, str | bool] = {"gpu_available": False, "renderer": "CPU", "nvenc": False}
    try:
        from gpu_renderer import create_gpu_context
        ctx = create_gpu_context()
        info["gpu_available"] = True
        info["renderer"] = ctx.info.get("GL_RENDERER", "OpenGL GPU")
        ctx.release()
    except Exception:
        pass
    info["nvenc"] = has_nvenc_encoder()
    return info


class VideoSource:
    def __init__(self, path: Path, vw: int, vh: int, fps: int, padding: float = 0.06):
        self.path = path
        self.vw = vw
        self.vh = vh
        self.fps = fps
        self.padding = padding
        self.frame_bytes = vw * vh * 3
        self.proc: Optional[subprocess.Popen] = None
        self._start_pipe()

    def _start_pipe(self) -> None:
        if self.proc is not None:
            try:
                self.proc.kill()
            except Exception:
                pass
        max_w = int(self.vw * (1.0 - 2 * self.padding))
        max_h = int(self.vh * (1.0 - 2 * self.padding))
        vf = (
            f"fps={self.fps},"
            f"scale={max_w}:{max_h}:force_original_aspect_ratio=decrease,"
            f"pad={self.vw}:{self.vh}:(ow-iw)/2:(oh-ih)/2:color=black"
        )
        cmd = [
            "ffmpeg", "-v", "error",
            "-stream_loop", "-1",
            "-i", str(self.path),
            "-vf", vf,
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-",
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)

    def read_frame(self) -> np.ndarray:
        assert self.proc is not None and self.proc.stdout is not None
        raw = self.proc.stdout.read(self.frame_bytes)
        if len(raw) < self.frame_bytes:
            self._start_pipe()
            raw = self.proc.stdout.read(self.frame_bytes)
        return np.frombuffer(raw, dtype=np.uint8).reshape((self.vh, self.vw, 3))

    def close(self) -> None:
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()


def enhance_colors(rgb: np.ndarray, saturation: float = 1.30, gain: float = 1.45) -> np.ndarray:
    f = rgb.astype(np.float32)
    luma = 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]
    out = luma[..., None] + (f - luma[..., None]) * saturation
    return np.clip(out * gain, 0.0, 255.0)


def build_3d_instance_buffer(
    rgb_grid: np.ndarray,
    ana: Dict[str, np.ndarray],
    seed: np.ndarray,
    aspect: float,
    depth_scale: float,
    build_mode: str,
) -> np.ndarray:
    """Construit le tableau (N, 14) float32 d'instances 3D pour le Vertex Shader."""
    gh, gw, _ = rgb_grid.shape
    mask = ana["mask"]
    if not np.any(mask):
        return np.zeros((0, 14), dtype=np.float32)

    luma = ana["luma"]
    edge_mag = ana["edge_mag"]
    dir_idx = ana["dir_idx"]
    saliency = ana["saliency"]
    depth = ana["depth"]
    y_rel_bottom = ana["y_rel_bottom"]
    dist_com = ana["dist_com"]

    ramp_max = len(GLYPH_RAMP) - 1
    base_idx = np.clip(np.power(luma, 0.82) * ramp_max, 1, ramp_max).astype(np.int32)
    target_idx = np.where(edge_mag > 0.36, dir_idx, base_idx).astype(np.float32)

    edge_boost = (1.0 + edge_mag * 0.32 + saliency * 0.14).astype(np.float32)
    colors = np.clip((rgb_grid / 255.0) * edge_boost[..., None], 0.0, 1.35)

    if build_mode == "smart":
        appear_delay = np.clip(
            y_rel_bottom * 0.48 + dist_com * 0.16 - edge_mag * 0.28 - saliency * 0.12 + seed * 0.18,
            0.0, 1.0,
        ).astype(np.float32)
    elif build_mode == "scan":
        appear_delay = ((1.0 - y_rel_bottom) * 0.82 + seed * 0.15).astype(np.float32)
    else:
        appear_delay = (y_rel_bottom * 0.45 + seed * 0.45).astype(np.float32)

    drift_delay = np.clip(
        (1.0 - dist_com) * 0.42 + (1.0 - edge_mag) * 0.25 + seed * 0.33,
        0.0, 1.0,
    ).astype(np.float32)

    # Coordonnées 3D normalisées [-aspect, +aspect] x [-1, +1] x [-depth_scale/2, +depth_scale/2]
    xs = np.linspace(-aspect * 0.92, aspect * 0.92, gw, dtype=np.float32)
    ys = np.linspace(0.92, -0.92, gh, dtype=np.float32)  # Y vers le haut en OpenGL
    gx_w, gy_w = np.meshgrid(xs, ys)
    gz_w = (depth - 0.5) * depth_scale

    m = mask
    inst = np.column_stack([
        gx_w[m], gy_w[m], gz_w[m],
        colors[m, 0], colors[m, 1], colors[m, 2],
        ana["nx3"][m], ana["ny3"][m], ana["nz3"][m],
        target_idx[m], appear_delay[m], drift_delay[m],
        seed[m], edge_mag[m],
    ]).astype(np.float32)
    return inst


def open_ffmpeg_encoder(
    output_path: Path,
    width: int,
    height: int,
    fps: int,
    use_nvenc: bool,
    audio_source: Optional[Path] = None,
) -> subprocess.Popen:
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-",
    ]
    if audio_source is not None:
        cmd += [
            "-i", str(audio_source),
            "-map", "0:v:0", "-map", "1:a:0",
            "-shortest", "-c:a", "aac", "-b:a", "192k",
        ]
    if use_nvenc:
        cmd += ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "19", "-pix_fmt", "yuv420p"]
    else:
        cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p"]
    cmd += ["-movflags", "+faststart", str(output_path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def generate_animation(
    args: argparse.Namespace,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> None:
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        sys.exit(f"Erreur : fichier introuvable : {input_path}")
    if not shutil.which("ffmpeg"):
        sys.exit("Erreur : ffmpeg est requis et doit être installé dans le PATH.")

    ext = input_path.suffix.lower()
    is_video = ext in VIDEO_EXTS
    if not is_video and ext not in IMAGE_EXTS:
        sys.exit(f"Format non supporté ({ext}).")

    # Auto-Directeur IA : détermine automatiquement les paramètres optimaux "effet wow"
    if getattr(args, "auto", False):
        from auto_director import analyze_and_recommend
        rec = analyze_and_recommend(input_path)
        p_rec = rec["params"]
        print(f"[Auto-Directeur IA] {rec['scene_type']} — {rec['summary']}")
        args.build_mode = p_rec["build_mode"]
        args.cell_size = p_rec["cell_size"]
        args.bloom = p_rec["bloom"]
        args.saturation = p_rec["saturation"]
        args.threshold = p_rec["threshold"]
        args.depth_scale = p_rec["depth_scale"]
        args.orbit = float(p_rec["orbit"])
        args.auto_bg = p_rec["auto_bg"]
        args.depth_ai = p_rec["depth_ai"]
        if args.duration is None:
            args.duration = float(p_rec["duration"])

    width = args.width
    height = args.height
    fps = args.fps
    cell_w = args.cell_size
    cell_h = int(round(cell_w * 1.5))
    gw = width // cell_w
    gh = height // cell_h
    grid_w = gw * cell_w
    grid_h = gh * cell_h

    font_path = args.font or find_monospace_font()
    auto_bg = getattr(args, "auto_bg", True)
    build_mode = getattr(args, "build_mode", "smart")
    backend_req = getattr(args, "backend", "auto")
    encoder_req = getattr(args, "encoder", "auto")
    use_depth_ai = getattr(args, "depth_ai", True)
    depth_scale = float(getattr(args, "depth_scale", 0.65))
    orbit_deg = float(getattr(args, "orbit", 22.0))

    # Sélection du backend GPU OpenGL
    gpu_renderer = None
    if backend_req in ("auto", "gpu"):
        try:
            from gpu_renderer import GPUGlyphRenderer
            atlas_gpu = build_glyph_atlas(font_path, cell_w, cell_h)
            gpu_renderer = GPUGlyphRenderer(width, height, atlas_gpu, bloom_strength=args.bloom)
            print(f"[GPU] Contexte OpenGL actif : {gpu_renderer.renderer_name}")
        except Exception as exc:
            if backend_req == "gpu":
                raise
            print(f"[GPU] Indisponible ({exc}), bascule sur CPU.")

    # Sélection encodeur NVENC vs CPU
    use_nvenc = False
    if encoder_req == "nvenc":
        use_nvenc = True
    elif encoder_req == "auto":
        use_nvenc = has_nvenc_encoder()
    print(f"[Encodeur] {'NVIDIA h264_nvenc (matériel)' if use_nvenc else 'libx264 (CPU)'}")

    has_audio = False
    video_src: Optional[VideoSource] = None
    static_rgb_grid: Optional[np.ndarray] = None
    static_analysis: Optional[Dict[str, np.ndarray]] = None

    if is_video:
        vid_dur, _, has_audio = probe_video(input_path)
        duration = args.duration if args.duration is not None else min(vid_dur, 15.0)
        video_src = VideoSource(input_path, grid_w, grid_h, fps=fps)
    else:
        duration = args.duration if args.duration is not None else 10.0
        img = Image.open(input_path)
        static_frame, alpha_map = fit_frame_to_viewport(img, grid_w, grid_h)
        rgb_small = static_frame.reshape(gh, cell_h, gw, cell_w, 3).mean(axis=(1, 3))
        alpha_grid = (
            alpha_map.reshape(gh, cell_h, gw, cell_w).mean(axis=(1, 3))
            if alpha_map is not None
            else None
        )

        # Profondeur 3D par IA (Depth Anything V2 Small ONNX)
        ai_depth = None
        if use_depth_ai:
            if progress_cb is not None:
                progress_cb(0, 100, "analyse IA profondeur 3D")
            from depth_ai import predict_depth_map
            ai_depth = predict_depth_map(static_frame, gh, gw)
            if ai_depth is not None:
                print("[Depth AI] Carte de profondeur 3D IA générée.")

        static_rgb_grid = enhance_colors(rgb_small, saturation=args.saturation, gain=1.45)
        static_analysis = analyze_frame_intelligence(
            rgb_small.astype(np.float32),
            alpha_grid,
            auto_bg=auto_bg,
            threshold=float(args.threshold),
            ai_depth_map=ai_depth,
        )

    total_frames = max(1, int(round(duration * fps)))
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    seed = rng.random((gh, gw), dtype=np.float32)

    audio_src = input_path if (is_video and has_audio and args.keep_audio) else None
    encoder = open_ffmpeg_encoder(output_path, width, height, fps, use_nvenc=use_nvenc, audio_source=audio_src)
    assert encoder.stdin is not None

    print(f"[Rendu] {total_frames} frames ({width}x{height} @ {fps}fps, {duration:.1f}s)...")

    try:
        if gpu_renderer is not None:
            # --- CHEMIN GPU 3D ULTRA-RAPIDE (OpenGL 4.6) ---
            aspect = width / max(height, 1)
            glyph_w_world = (2.0 * aspect * 0.92 / max(gw, 1)) * 1.15
            glyph_h_world = (2.0 * 0.92 / max(gh, 1)) * 1.15
            mode_id = BUILD_MODE_MAP.get(build_mode, 0)

            if not is_video:
                assert static_rgb_grid is not None and static_analysis is not None
                inst = build_3d_instance_buffer(
                    static_rgb_grid, static_analysis, seed, aspect, depth_scale, build_mode
                )
                gpu_renderer.upload_instances(inst)
                print(f"[GPU] {len(inst):,} glyphes 3D chargés en VRAM.")

            for f_idx in range(total_frames):
                t = f_idx / fps
                progress = f_idx / max(total_frames - 1, 1)

                if is_video:
                    assert video_src is not None
                    raw_frame = video_src.read_frame()
                    rgb_small = raw_frame.reshape(gh, cell_h, gw, cell_w, 3).mean(axis=(1, 3))
                    rgb_grid = enhance_colors(rgb_small, saturation=args.saturation, gain=1.45)
                    ana = analyze_frame_intelligence(
                        rgb_small.astype(np.float32), None, auto_bg=auto_bg, threshold=float(args.threshold)
                    )
                    inst = build_3d_instance_buffer(
                        rgb_grid, ana, seed, aspect, depth_scale, build_mode
                    )
                    gpu_renderer.upload_instances(inst)

                frame_bytes = gpu_renderer.render_frame(
                    t=t,
                    progress=progress,
                    glyph_w_world=glyph_w_world,
                    glyph_h_world=glyph_h_world,
                    orbit_deg=orbit_deg,
                    build_mode_id=mode_id,
                )
                encoder.stdin.write(frame_bytes)

                if progress_cb is not None:
                    phase_label = HUD_PHASES[-1]["status"]
                    for p_info in HUD_PHASES:
                        if progress <= p_info["end"]:
                            phase_label = p_info["status"]
                            break
                    progress_cb(f_idx + 1, total_frames, phase_label)

                if (f_idx + 1) % max(1, total_frames // 5) == 0 or f_idx == total_frames - 1:
                    pct = int(round((f_idx + 1) / total_frames * 100))
                    print(f"    -> {pct:3d}% ({f_idx + 1}/{total_frames} frames)")
        else:
            # --- FALLBACK CPU ---
            atlas_cpu = build_cpu_atlas(font_path, cell_w, cell_h)
            pad_left = (width - grid_w) // 2
            pad_top = (height - grid_h) // 2
            gx_i, gy_i = np.meshgrid(np.arange(gw), np.arange(gh))
            home_x = (gx_i * cell_w).astype(np.float32)
            home_y = (gy_i * cell_h).astype(np.float32)
            ramp_max = len(GLYPH_RAMP) - 1

            for f_idx in range(total_frames):
                t = f_idx / fps
                progress = f_idx / max(total_frames - 1, 1)
                if is_video:
                    assert video_src is not None
                    raw_frame = video_src.read_frame()
                    rgb_small = raw_frame.reshape(gh, cell_h, gw, cell_w, 3).mean(axis=(1, 3))
                    rgb_grid = enhance_colors(rgb_small, saturation=args.saturation, gain=1.45)
                    ana = analyze_frame_intelligence(
                        rgb_small.astype(np.float32), None, auto_bg=auto_bg, threshold=float(args.threshold)
                    )
                else:
                    assert static_rgb_grid is not None and static_analysis is not None
                    rgb_grid = static_rgb_grid
                    ana = static_analysis

                mask = ana["mask"]
                base_idx = np.clip(np.power(ana["luma"], 0.82) * ramp_max, 1, ramp_max).astype(np.int32)
                target_idx = np.where(ana["edge_mag"] > 0.36, ana["dir_idx"], base_idx)
                px = home_x + (ana["depth"] - 0.5) * math.sin(t * 0.9) * width * 0.018
                py = home_y + (ana["depth"] - 0.5) * math.cos(t * 0.65) * width * 0.010

                grid_canvas = np.zeros((grid_h, grid_w, 3), dtype=np.float32)
                ix = np.rint(px).astype(np.int32).ravel()
                iy = np.rint(py).astype(np.int32).ravel()
                ci = target_idx.ravel()
                col = rgb_grid.reshape(-1, 3)
                al = mask.astype(np.float32).ravel()
                valid = (al > 0.02) & (ci > 0) & (ix >= 0) & (iy >= 0) & (ix + cell_w <= grid_w) & (iy + cell_h <= grid_h)
                if np.any(valid):
                    ix, iy, ci, col = ix[valid], iy[valid], ci[valid], col[valid]
                    glyphs = atlas_cpu[ci]
                    for dy in range(cell_h):
                        for dx in range(cell_w):
                            g = glyphs[:, dy, dx]
                            nz = g > 0.03
                            if np.any(nz):
                                np.maximum.at(grid_canvas, (iy[nz] + dy, ix[nz] + dx), col[nz] * g[nz, None])

                viewport = np.zeros((height, width, 3), dtype=np.float32)
                viewport[pad_top : pad_top + grid_h, pad_left : pad_left + grid_w] = grid_canvas
                u8 = np.clip(viewport, 0, 255).astype(np.uint8)
                encoder.stdin.write(u8.tobytes())
                if progress_cb is not None:
                    progress_cb(f_idx + 1, total_frames, "rendu CPU")

    finally:
        encoder.stdin.close()
        encoder.wait()
        if video_src is not None:
            video_src.close()
        if gpu_renderer is not None:
            gpu_renderer.release()

    if encoder.returncode != 0:
        sys.exit("Erreur lors de l'encodage FFmpeg.")
    print(f"[OK] Vidéo générée : {output_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Génère une animation vidéo 3D plein écran en glyphes lumineux sur GPU."
    )
    p.add_argument("input", help="Chemin vers l'image ou la vidéo")
    p.add_argument("-o", "--output", default="glyph_output.mp4", help="Chemin du fichier MP4 de sortie")
    p.add_argument("--width", type=int, default=1080, help="Largeur (défaut: 1080)")
    p.add_argument("--height", type=int, default=1920, help="Hauteur (défaut: 1920)")
    p.add_argument("--fps", type=int, default=60, help="Images par seconde (défaut: 60)")
    p.add_argument("--duration", type=float, default=None, help="Durée en secondes (défaut: 10s image / durée vidéo)")
    p.add_argument("--cell-size", type=int, default=6, help="Largeur d'un glyphe en pixels (défaut: 6)")
    p.add_argument("--threshold", type=int, default=16, help="Sensibilité isolation du fond (0-80, défaut: 16)")
    p.add_argument("--no-auto-bg", dest="auto_bg", action="store_false", help="Désactiver la détection auto du fond")
    p.add_argument("--no-depth-ai", dest="depth_ai", action="store_false", help="Désactiver l'IA de profondeur 3D")
    p.add_argument("--depth-scale", type=float, default=0.50, help="Amplitude du relief 3D (défaut: 0.50)")
    p.add_argument("--orbit", type=float, default=20.0, help="Angle de rotation orbitale 3D en degrés (défaut: 20)")
    p.add_argument("--backend", choices=["auto", "gpu", "cpu"], default="auto", help="Moteur de rendu (défaut: auto)")
    p.add_argument("--encoder", choices=["auto", "nvenc", "cpu"], default="auto", help="Encodeur vidéo (défaut: auto)")
    p.add_argument("--saturation", type=float, default=1.30, help="Saturation des couleurs (défaut: 1.30)")
    p.add_argument("--bloom", type=float, default=0.85, help="Intensité du halo lumineux (défaut: 0.85)")
    p.add_argument("--font", type=str, default=None, help="Chemin vers une police .ttf/.otf monospace")
    p.add_argument("--build-mode", choices=["smart", "swirl", "scan"], default="smart", help="Mode de construction")
    p.add_argument("--auto", action="store_true", help="Auto-Directeur IA : règle automatiquement tous les paramètres pour un effet optimal")
    p.add_argument("--keep-audio", action="store_true", help="Conserver l'audio si l'entrée est une vidéo")
    p.set_defaults(auto_bg=True, depth_ai=True)
    return p.parse_args()


def main() -> None:
    generate_animation(parse_args())


if __name__ == "__main__":
    main()
