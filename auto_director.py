#!/usr/bin/env python3
"""
Auto-Directeur IA — Analyse une image (ou la première frame d'une vidéo)
et détermine automatiquement les paramètres optimaux pour un rendu 3D
fluide, équilibré et spectaculaire ("effet wow").
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict, Any

import numpy as np
from PIL import Image

from glyph_animate import IMAGE_EXTS, VIDEO_EXTS, sobel_gradients


def _extract_sample_image(path: Path) -> Image.Image:
    """Charge l'image ou extrait une frame représentative d'une vidéo."""
    ext = path.suffix.lower()
    if ext in VIDEO_EXTS:
        cmd = [
            "ffmpeg", "-v", "error",
            "-ss", "0.5",
            "-i", str(path),
            "-frames:v", "1",
            "-vf", "scale=384:-1",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-",
        ]
        # Fallback simple via image2pipe PNG pour récupérer la taille exacte
        cmd_png = [
            "ffmpeg", "-v", "error",
            "-i", str(path),
            "-frames:v", "1",
            "-f", "image2pipe",
            "-vcodec", "png",
            "-",
        ]
        raw = subprocess.check_output(cmd_png, timeout=10)
        from io import BytesIO
        return Image.open(BytesIO(raw))
    return Image.open(path)


def analyze_and_recommend(path: Path) -> Dict[str, Any]:
    """
    Inspecte la géométrie, le fond, la richesse des contours, la saturation
    et le contraste de l'image pour recommander les réglages optimaux.
    """
    is_video = path.suffix.lower() in VIDEO_EXTS
    img = _extract_sample_image(path)
    iw, ih = img.size
    has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)

    # Miniature d'analyse rapide (256px max)
    thumb_rgba = img.convert("RGBA")
    thumb_rgba.thumbnail((256, 256), Image.Resampling.LANCZOS)
    arr_rgba = np.asarray(thumb_rgba, dtype=np.float32)
    rgb = arr_rgba[..., :3]
    alpha = arr_rgba[..., 3] / 255.0
    really_transparent = has_alpha and float(alpha.min()) < 0.90

    luma = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]) / 255.0
    _, _, edge_mag, _ = sobel_gradients(luma)

    # Analyse des bords pour détecter le type de fond
    border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0)
    bg_color = np.median(border, axis=0)
    bg_spread = float(np.median(np.linalg.norm(border - bg_color, axis=-1)))
    bg_luma = float(0.2126 * bg_color[0] + 0.7152 * bg_color[1] + 0.0722 * bg_color[2]) / 255.0

    # Statistiques visuelles
    edge_density = float((edge_mag > 0.25).mean())
    c_max = rgb.max(axis=-1) / 255.0
    c_min = rgb.min(axis=-1) / 255.0
    mean_sat = float(((c_max - c_min) / (c_max + 1e-4)).mean())
    mean_luma = float(luma.mean())
    img_ratio = iw / max(ih, 1)

    # 1. Format conseillé selon les proportions de la source
    if img_ratio > 1.25:
        aspect = "16:9"
    elif img_ratio < 0.82:
        aspect = "9:16"
    else:
        aspect = "1:1"

    # 2. Classification du type de scène & isolation du fond
    reasons = []
    if really_transparent:
        scene_type = "Sujet détouré (PNG transparent)"
        auto_bg = True
        threshold = 12
        build_mode = "smart"
        depth_scale = 0.62
        orbit = 24
        reasons.append("transparence détectée → silhouette isolée proprement")
    elif bg_spread < 28.0 and bg_luma < 0.16:
        scene_type = "Sujet lumineux sur fond sombre"
        auto_bg = True
        threshold = 14
        build_mode = "smart"
        depth_scale = 0.60
        orbit = 22
        reasons.append("fond noir uniforme → rendu néon cinématique")
    elif bg_spread < 38.0 and bg_luma > 0.72:
        scene_type = "Objet / Logo sur fond clair"
        auto_bg = True
        threshold = int(min(32, max(16, bg_spread * 0.9 + 14)))
        build_mode = "swirl" if edge_density < 0.14 else "smart"
        depth_scale = 0.55
        orbit = 24
        reasons.append("fond clair détecté → suppression auto du fond")
    elif bg_spread < 42.0:
        scene_type = "Sujet sur fond studio / coloré"
        auto_bg = True
        threshold = int(min(34, max(18, bg_spread * 0.8 + 16)))
        build_mode = "smart"
        depth_scale = 0.58
        orbit = 20
        reasons.append("fond studio uniforme → sujet isolé en 3D")
    else:
        scene_type = "Scène complète / Photo détaillée"
        auto_bg = False
        threshold = 6
        build_mode = "smart"
        depth_scale = 0.65
        orbit = 13
        reasons.append("arrière-plan riche → scène complète conservée avec fenêtre 3D douce")

    # 3. Finesse des glyphes selon la densité de détails
    if edge_density > 0.22:
        cell_size = 5
        reasons.append("détails fins → glyphes 5px haute précision")
    elif edge_density > 0.11:
        cell_size = 6
        reasons.append("équilibre netteté/texture → glyphes 6px")
    else:
        cell_size = 7
        reasons.append("formes épurées → glyphes 7px expressifs")

    # 4. Bloom & Saturation adaptés à la dynamique couleur
    if mean_sat < 0.22:
        saturation = 1.45
        bloom = 0.95
        reasons.append("teintes douces → boost couleur & halo")
    elif mean_sat > 0.55:
        saturation = 1.18
        bloom = 0.78
    else:
        saturation = 1.30
        bloom = 0.88

    if mean_luma > 0.68 and not auto_bg:
        bloom = max(0.55, bloom - 0.18)

    # 5. Durée & fluidité
    duration = 10 if not is_video else 8
    fps = 60
    quality = 1080 if not is_video else 720

    return {
        "scene_type": scene_type,
        "summary": " · ".join(reasons[:3]),
        "params": {
            "build_mode": build_mode,
            "aspect": aspect,
            "quality": quality,
            "duration": duration,
            "fps": fps,
            "cell_size": cell_size,
            "bloom": round(bloom, 2),
            "saturation": round(saturation, 2),
            "threshold": threshold,
            "depth_scale": round(depth_scale, 2),
            "orbit": int(orbit),
            "auto_bg": auto_bg,
            "depth_ai": not is_video,
        },
    }
