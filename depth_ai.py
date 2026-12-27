#!/usr/bin/env python3
"""
Module d'estimation de profondeur 3D par IA (Depth Anything V2 Small ONNX).
Télécharge et met en cache le modèle quantifié (~25 Mo) dans ./models/
et fournit une carte de profondeur normalisée [0, 1] + normales 3D (nx, ny, nz).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

MODELS_DIR = Path(__file__).resolve().parent / "models"
MODEL_FILENAME = "depth_anything_v2_small_q.onnx"
MODEL_URLS = [
    "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx",
    "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_fp16.onnx",
]

_SESSION = None
_SESSION_FAILED = False


def ensure_model(progress_msg: bool = True) -> Optional[Path]:
    """Vérifie la présence locale du modèle ONNX ou le télécharge une seule fois."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = MODELS_DIR / MODEL_FILENAME
    if target.is_file() and target.stat().st_size > 1_000_000:
        return target

    tmp = target.with_suffix(".tmp")
    for url in MODEL_URLS:
        try:
            if progress_msg:
                print(f"[Depth AI] Téléchargement du modèle 3D ({url.rsplit('/', 1)[-1]})...")
            req = urllib.request.Request(url, headers={"User-Agent": "GlyphAnimator/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
                total = int(resp.headers.get("Content-Length", "0") or 0)
                done = 0
                last_pct = -1
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    if total > 0 and progress_msg:
                        pct = int(done * 100 / total)
                        if pct >= last_pct + 20:
                            print(f"    -> modèle 3D : {pct}% ({done // 1048576}/{total // 1048576} Mo)")
                            last_pct = pct
            tmp.replace(target)
            if progress_msg:
                print(f"[Depth AI] Modèle prêt : {target}")
            return target
        except Exception as exc:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if progress_msg:
                print(f"[Depth AI] Échec source {url}: {exc}")
    return None


def _get_session():
    global _SESSION, _SESSION_FAILED
    if _SESSION is not None:
        return _SESSION
    if _SESSION_FAILED:
        return None
    try:
        import onnxruntime as ort

        model_path = ensure_model(progress_msg=True)
        if model_path is None:
            _SESSION_FAILED = True
            return None

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        avail = ort.get_available_providers()
        use_providers = [p for p in providers if p in avail] or ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _SESSION = ort.InferenceSession(str(model_path), sess_options=opts, providers=use_providers)
        return _SESSION
    except Exception as exc:
        print(f"[Depth AI] Indisponible ({exc}), utilisation de la profondeur heuristique.")
        _SESSION_FAILED = True
        return None


def predict_depth_map(rgb_uint8: np.ndarray, out_h: int, out_w: int) -> Optional[np.ndarray]:
    """
    Prédit une carte de profondeur 3D normalisée [0, 1] (1 = proche caméra, 0 = loin)
    à la résolution (out_h, out_w). Retourne None si le modèle n'est pas disponible.
    """
    sess = _get_session()
    if sess is None:
        return None

    try:
        inp = sess.get_inputs()[0]
        # Depth Anything V2 utilise 518x518 (multiple de 14)
        size = 518
        if isinstance(inp.shape[2], int) and inp.shape[2] > 0:
            size = inp.shape[2]

        img = Image.fromarray(rgb_uint8, mode="RGB").resize((size, size), Image.Resampling.BICUBIC)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        tensor = arr.transpose(2, 0, 1)[None, ...]  # (1, 3, H, W)
        if inp.type == "tensor(float16)":
            tensor = tensor.astype(np.float16)

        out = sess.run(None, {inp.name: tensor})[0]
        depth = np.squeeze(out).astype(np.float32)

        # Normalisation robuste (percentiles 2-98 pour ignorer les pics aberrants)
        lo = float(np.percentile(depth, 2))
        hi = float(np.percentile(depth, 98))
        depth = np.clip((depth - lo) / max(hi - lo, 1e-5), 0.0, 1.0)

        # Redimensionnement vers la grille de glyphes
        d_img = Image.fromarray((depth * 255.0).astype(np.uint8), mode="L")
        d_resized = d_img.resize((out_w, out_h), Image.Resampling.BILINEAR)
        return np.asarray(d_resized, dtype=np.float32) / 255.0
    except Exception as exc:
        print(f"[Depth AI] Erreur d'inférence ({exc}), fallback heuristique.")
        return None


def depth_to_normals_3d(depth: np.ndarray, strength: float = 3.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcule les normales 3D unitaires (nx, ny, nz) depuis une carte de profondeur [0, 1]."""
    p = np.pad(depth, 1, mode="edge")
    dz_dx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    ) * 0.25
    dz_dy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    ) * 0.25

    nx = -dz_dx * strength
    ny = dz_dy * strength  # Y pointe vers le haut en 3D OpenGL
    nz = np.ones_like(depth, dtype=np.float32)
    length = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    return (nx / length).astype(np.float32), (ny / length).astype(np.float32), (nz / length).astype(np.float32)
