#!/usr/bin/env python3
"""
Interface Web locale pour Glyph Video Animator (aucune dépendance externe).
Lance un serveur local sur http://127.0.0.1:8765 pour déposer une image ou
une vidéo, configurer l'animation, suivre le rendu en direct et télécharger le MP4.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import tempfile
import threading
import traceback
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Dict

from auto_director import analyze_and_recommend
from glyph_animate import IMAGE_EXTS, VIDEO_EXTS, detect_gpu_info, generate_animation

WORK_DIR = Path(tempfile.gettempdir()) / "glyph_animator_web"
WORK_DIR.mkdir(parents=True, exist_ok=True)

JOBS: Dict[str, dict] = {}
JOBS_LOCK = threading.Lock()
GPU_INFO = detect_gpu_info()

HTML_PAGE = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Glyph Video Animator — Studio</title>
<style>
  :root {
    --bg: #050708;
    --panel: #0b0f11;
    --border: #1b2428;
    --text: #dce6e3;
    --muted: #7b8e89;
    --accent: #38d28c;
    --accent-dim: rgba(56, 210, 140, 0.14);
    --danger: #f45b69;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: "JetBrains Mono", "Fira Code", ui-monospace, SFMono-Regular, Menlo, monospace;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
  }
  header {
    padding: 18px 28px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #070a0b;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-size: 15px; font-weight: 600; }
  .dot {
    width: 9px; height: 9px; border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 10px var(--accent);
  }
  .sub { color: var(--muted); font-size: 12px; }
  main {
    flex: 1;
    max-width: 1180px;
    width: 100%;
    margin: 0 auto;
    padding: 26px 22px 40px;
    display: grid;
    grid-template-columns: 420px 1fr;
    gap: 24px;
  }
  @media (max-width: 920px) { main { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px;
  }
  h2 {
    margin: 0 0 16px;
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--accent);
  }
  .dropzone {
    border: 1.5px dashed #2a3a3f;
    border-radius: 10px;
    padding: 24px 16px;
    text-align: center;
    cursor: pointer;
    transition: border-color 0.2s, background 0.2s;
    background: #070b0d;
  }
  .dropzone.dragover, .dropzone:hover {
    border-color: var(--accent);
    background: var(--accent-dim);
  }
  .dropzone input { display: none; }
  .dropzone .title { font-size: 14px; margin-bottom: 6px; }
  .dropzone .hint { font-size: 11px; color: var(--muted); }
  .preview-thumb {
    margin-top: 12px;
    max-height: 150px;
    max-width: 100%;
    border-radius: 6px;
    border: 1px solid var(--border);
    display: none;
  }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 14px; }
  .field { display: flex; flex-direction: column; gap: 6px; margin-top: 12px; }
  label { font-size: 11px; color: var(--muted); display: flex; justify-content: space-between; }
  label span.val { color: var(--accent); }
  select, input[type="number"] {
    background: #06090a;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 8px 10px;
    font-family: inherit;
    font-size: 12px;
  }
  input[type="range"] { width: 100%; accent-color: var(--accent); }
  .checks { display: flex; gap: 16px; margin-top: 14px; flex-wrap: wrap; }
  .check { display: flex; align-items: center; gap: 7px; font-size: 12px; color: var(--text); cursor: pointer; }
  .check input { accent-color: var(--accent); }
  button.primary {
    margin-top: 18px;
    width: 100%;
    padding: 12px;
    border: none;
    border-radius: 8px;
    background: var(--accent);
    color: #03150c;
    font-family: inherit;
    font-weight: 700;
    font-size: 13px;
    cursor: pointer;
    transition: opacity 0.2s;
  }
  button.primary:disabled { opacity: 0.45; cursor: not-allowed; }
  .stage {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    min-height: 540px;
    position: relative;
  }
  .empty-state { text-align: center; color: var(--muted); font-size: 13px; max-width: 340px; line-height: 1.6; }
  .progress-box { width: 100%; max-width: 420px; display: none; text-align: center; }
  .bar-bg {
    height: 10px; background: #10171a; border-radius: 99px;
    overflow: hidden; border: 1px solid var(--border); margin: 12px 0;
  }
  .bar-fill { height: 100%; width: 0%; background: var(--accent); transition: width 0.2s; }
  .phase-txt { font-size: 12px; color: var(--accent); }
  .frame-txt { font-size: 11px; color: var(--muted); margin-top: 4px; }
  .result-box { display: none; flex-direction: column; align-items: center; gap: 14px; width: 100%; }
  video.result-video {
    max-height: 620px;
    max-width: 100%;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: #000;
  }
  a.download-btn {
    display: inline-block;
    padding: 10px 20px;
    background: var(--accent-dim);
    border: 1px solid var(--accent);
    color: var(--accent);
    text-decoration: none;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
  }
  a.download-btn:hover { background: var(--accent); color: #03150c; }
  .error-msg { color: var(--danger); font-size: 12px; margin-top: 10px; display: none; white-space: pre-wrap; }
  .ai-banner {
    margin-top: 12px;
    padding: 10px 12px;
    border-radius: 8px;
    background: var(--accent-dim);
    border: 1px solid rgba(56, 210, 140, 0.35);
    font-size: 11px;
    line-height: 1.5;
    display: none;
  }
  .ai-banner strong { color: var(--accent); display: block; margin-bottom: 2px; font-size: 12px; }
  .ai-toggle {
    margin-top: 12px;
    padding: 9px 12px;
    border-radius: 8px;
    background: #070d0b;
    border: 1px solid #1b342a;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-size: 12px;
  }
  .btn-mini {
    background: var(--accent-dim);
    border: 1px solid rgba(56, 210, 140, 0.45);
    color: var(--accent);
    border-radius: 6px;
    padding: 4px 9px;
    font-family: inherit;
    font-size: 11px;
    cursor: pointer;
    white-space: nowrap;
  }
  .btn-mini:hover { background: var(--accent); color: #03150c; }
  .btn-mini:disabled { opacity: 0.4; cursor: not-allowed; }
  .presets {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    margin-top: 10px;
  }
  .preset-pill {
    background: #080d0f;
    border: 1px solid var(--border);
    color: var(--muted);
    border-radius: 99px;
    padding: 4px 10px;
    font-family: inherit;
    font-size: 11px;
    cursor: pointer;
  }
  .preset-pill:hover { border-color: var(--accent); color: var(--accent); }
</style>
</head>
<body>
<header>
  <div class="brand"><span class="dot"></span> Glyph Animator 3D Studio</div>
  <div class="sub" id="gpuBadge">__GPU_BADGE__</div>
</header>

<main>
  <section class="card">
    <h2>1. Source & Paramètres</h2>
    <div class="dropzone" id="dropzone">
      <input type="file" id="fileInput" accept="image/*,video/*" />
      <div class="title" id="dropTitle">Glissez une image ou vidéo ici</div>
      <div class="hint">PNG, JPG, WEBP, MP4, MOV, WEBM, GIF</div>
      <img id="imgPreview" class="preview-thumb" alt="Aperçu" />
      <video id="vidPreview" class="preview-thumb" muted loop playsinline></video>
    </div>

    <div class="ai-toggle">
      <label class="check"><input type="checkbox" id="autoDirector" checked /> Auto-Directeur IA (Effet Wow)</label>
      <button type="button" class="btn-mini" id="reanalyzeBtn" disabled>Ré-analyser</button>
    </div>
    <div class="ai-banner" id="aiBanner">
      <strong id="aiSceneTitle">Analyse IA…</strong>
      <span id="aiSceneSummary"></span>
    </div>
    <div class="presets">
      <button type="button" class="preset-pill" data-preset="cinema">✦ Néon Cinéma</button>
      <button type="button" class="preset-pill" data-preset="sculpture">✦ Sculpture 3D</button>
      <button type="button" class="preset-pill" data-preset="vortex">✦ Vortex Énergie</button>
      <button type="button" class="preset-pill" data-preset="fullphoto">✦ Photo Complète</button>
    </div>

    <div class="field">
      <label>Mode de construction</label>
      <select id="buildMode">
        <option value="smart" selected>Construction intelligente (Contours + Squelette + 3D)</option>
        <option value="swirl">Tourbillon de particules</option>
        <option value="scan">Scan matriciel</option>
      </select>
    </div>

    <div class="grid2">
      <div class="field">
        <label>Format</label>
        <select id="aspect">
          <option value="9:16" selected>9:16 Vertical (Reels)</option>
          <option value="16:9">16:9 Paysage</option>
          <option value="1:1">1:1 Carré</option>
        </select>
      </div>
      <div class="field">
        <label>Qualité</label>
        <select id="quality">
          <option value="540">Rapide (540p)</option>
          <option value="720" selected>HD (720p)</option>
          <option value="1080">Full HD (1080p)</option>
        </select>
      </div>
    </div>

    <div class="grid2">
      <div class="field">
        <label>Durée (sec)</label>
        <input type="number" id="duration" value="8" min="2" max="30" step="1" />
      </div>
      <div class="field">
        <label>FPS</label>
        <select id="fps">
          <option value="30">30 fps</option>
          <option value="60" selected>60 fps (GPU)</option>
        </select>
      </div>
    </div>

    <div class="field">
      <label>Relief 3D (Profondeur) <span class="val" id="depthVal">0.65</span></label>
      <input type="range" id="depthScale" min="0" max="1.6" step="0.05" value="0.65" />
    </div>

    <div class="field">
      <label>Rotation caméra 3D <span class="val" id="orbitVal">22°</span></label>
      <input type="range" id="orbit" min="0" max="45" step="1" value="22" />
    </div>

    <div class="field">
      <label>Taille des glyphes (plus petit = plus fin) <span class="val" id="cellVal">6 px</span></label>
      <input type="range" id="cellSize" min="4" max="12" value="6" />
    </div>

    <div class="field">
      <label>Halo lumineux (Bloom) <span class="val" id="bloomVal">0.85</span></label>
      <input type="range" id="bloom" min="0" max="1.5" step="0.05" value="0.85" />
    </div>

    <div class="field">
      <label>Saturation des couleurs <span class="val" id="satVal">1.30</span></label>
      <input type="range" id="saturation" min="0.5" max="2.0" step="0.05" value="1.30" />
    </div>

    <div class="field">
      <label>Sensibilité isolation du fond <span class="val" id="threshVal">16</span></label>
      <input type="range" id="threshold" min="0" max="80" value="16" />
    </div>

    <div class="checks">
      <label class="check"><input type="checkbox" id="useGpu" checked /> Accélération GPU (OpenGL + NVENC)</label>
      <label class="check"><input type="checkbox" id="depthAi" checked /> IA Profondeur 3D</label>
      <label class="check"><input type="checkbox" id="autoBg" checked /> Détection auto du fond</label>
      <label class="check"><input type="checkbox" id="keepAudio" checked /> Garder audio (vidéo)</label>
    </div>

    <button class="primary" id="renderBtn" disabled>Générer l'animation MP4</button>
    <div class="error-msg" id="errorMsg"></div>
  </section>

  <section class="card stage">
    <div class="empty-state" id="emptyState">
      Importez n'importe quelle image ou vidéo à gauche puis cliquez sur
      <strong>Générer l'animation MP4</strong>.<br /><br />
      La détection intelligente isole automatiquement le sujet (fond blanc, noir, coloré ou PNG transparent),
      oriente les glyphes sur les contours et ajoute un léger mouvement de profondeur 3D — <strong>plein écran, sans lignes de code</strong>.
    </div>

    <div class="progress-box" id="progressBox">
      <div class="phase-txt" id="phaseTxt">Initialisation...</div>
      <div class="bar-bg"><div class="bar-fill" id="barFill"></div></div>
      <div class="frame-txt" id="frameTxt">0%</div>
    </div>

    <div class="result-box" id="resultBox">
      <video id="resultVideo" class="result-video" controls autoplay loop playsinline></video>
      <a id="downloadBtn" class="download-btn" download="glyph_animation.mp4">Télécharger la vidéo MP4</a>
    </div>
  </section>
</main>

<script>
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('fileInput');
  const dropTitle = document.getElementById('dropTitle');
  const imgPreview = document.getElementById('imgPreview');
  const vidPreview = document.getElementById('vidPreview');
  const renderBtn = document.getElementById('renderBtn');
  const errorMsg = document.getElementById('errorMsg');
  const emptyState = document.getElementById('emptyState');
  const progressBox = document.getElementById('progressBox');
  const phaseTxt = document.getElementById('phaseTxt');
  const barFill = document.getElementById('barFill');
  const frameTxt = document.getElementById('frameTxt');
  const resultBox = document.getElementById('resultBox');
  const resultVideo = document.getElementById('resultVideo');
  const downloadBtn = document.getElementById('downloadBtn');

  let selectedFile = null;
  const aiBanner = document.getElementById('aiBanner');
  const aiSceneTitle = document.getElementById('aiSceneTitle');
  const aiSceneSummary = document.getElementById('aiSceneSummary');
  const reanalyzeBtn = document.getElementById('reanalyzeBtn');

  document.getElementById('cellSize').oninput = e => document.getElementById('cellVal').textContent = e.target.value + ' px';
  document.getElementById('bloom').oninput = e => document.getElementById('bloomVal').textContent = Number(e.target.value).toFixed(2);
  document.getElementById('saturation').oninput = e => document.getElementById('satVal').textContent = Number(e.target.value).toFixed(2);
  document.getElementById('threshold').oninput = e => document.getElementById('threshVal').textContent = e.target.value;
  document.getElementById('depthScale').oninput = e => document.getElementById('depthVal').textContent = Number(e.target.value).toFixed(2);
  document.getElementById('orbit').oninput = e => document.getElementById('orbitVal').textContent = e.target.value + '°';

  const PRESETS = {
    cinema:    { build_mode: 'smart', cell_size: 6, bloom: 0.95, saturation: 1.35, depth_scale: 0.60, orbit: 22, auto_bg: true,  threshold: 16, fps: 60 },
    sculpture: { build_mode: 'smart', cell_size: 5, bloom: 0.72, saturation: 1.25, depth_scale: 0.90, orbit: 30, auto_bg: true,  threshold: 18, fps: 60 },
    vortex:    { build_mode: 'swirl', cell_size: 6, bloom: 1.05, saturation: 1.45, depth_scale: 0.55, orbit: 26, auto_bg: true,  threshold: 16, fps: 60 },
    fullphoto: { build_mode: 'smart', cell_size: 5, bloom: 0.70, saturation: 1.25, depth_scale: 0.65, orbit: 13, auto_bg: false, threshold: 4,  fps: 60 },
  };
  document.querySelectorAll('.preset-pill').forEach(btn => {
    btn.onclick = () => {
      const p = PRESETS[btn.dataset.preset];
      if (!p) return;
      applyRecommendedParams({ scene_type: 'Préréglage ' + btn.textContent.replace('✦ ', ''), summary: 'Paramètres appliqués (modifiables librement)', params: p }, false);
    };
  });

  async function runAutoAnalyze(file) {
    if (!file) return;
    aiBanner.style.display = 'block';
    aiSceneTitle.textContent = '● Analyse intelligente en cours…';
    aiSceneSummary.textContent = '';
    try {
      const fd = new FormData();
      fd.append('file', file);
      const res = await fetch('/api/analyze', { method: 'POST', body: fd });
      const data = await res.json();
      if (res.ok && data.params) {
        applyRecommendedParams(data, true);
      }
    } catch (e) {
      aiBanner.style.display = 'none';
    }
  }
  reanalyzeBtn.onclick = () => runAutoAnalyze(selectedFile);

  dropzone.onclick = () => fileInput.click();
  dropzone.ondragover = e => { e.preventDefault(); dropzone.classList.add('dragover'); };
  dropzone.ondragleave = () => dropzone.classList.remove('dragover');
  dropzone.ondrop = e => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
  };
  fileInput.onchange = () => { if (fileInput.files.length) handleFile(fileInput.files[0]); };

  async function handleFile(file) {
    selectedFile = file;
    dropTitle.textContent = file.name;
    renderBtn.disabled = false;
    reanalyzeBtn.disabled = false;
    errorMsg.style.display = 'none';
    const url = URL.createObjectURL(file);
    if (file.type.startsWith('video/')) {
      imgPreview.style.display = 'none';
      vidPreview.src = url;
      vidPreview.style.display = 'inline-block';
      vidPreview.play().catch(() => {});
    } else {
      vidPreview.style.display = 'none';
      imgPreview.src = url;
      imgPreview.style.display = 'inline-block';
    }

    if (document.getElementById('autoDirector').checked) {
      await runAutoAnalyze(file);
    }
  }

  function applyRecommendedParams(data, updateFormat = true) {
    const p = data.params;
    if (p.build_mode) document.getElementById('buildMode').value = p.build_mode;
    if (updateFormat && p.aspect) document.getElementById('aspect').value = p.aspect;
    if (updateFormat && p.quality) document.getElementById('quality').value = String(p.quality);
    if (updateFormat && p.duration) document.getElementById('duration').value = String(p.duration);
    if (p.fps) document.getElementById('fps').value = String(p.fps);
    if (p.cell_size !== undefined) {
      document.getElementById('cellSize').value = String(p.cell_size);
      document.getElementById('cellVal').textContent = p.cell_size + ' px';
    }
    if (p.bloom !== undefined) {
      document.getElementById('bloom').value = String(p.bloom);
      document.getElementById('bloomVal').textContent = Number(p.bloom).toFixed(2);
    }
    if (p.saturation !== undefined) {
      document.getElementById('saturation').value = String(p.saturation);
      document.getElementById('satVal').textContent = Number(p.saturation).toFixed(2);
    }
    if (p.threshold !== undefined) {
      document.getElementById('threshold').value = String(p.threshold);
      document.getElementById('threshVal').textContent = String(p.threshold);
    }
    if (p.depth_scale !== undefined) {
      document.getElementById('depthScale').value = String(p.depth_scale);
      document.getElementById('depthVal').textContent = Number(p.depth_scale).toFixed(2);
    }
    if (p.orbit !== undefined) {
      document.getElementById('orbit').value = String(p.orbit);
      document.getElementById('orbitVal').textContent = p.orbit + '°';
    }
    if (p.auto_bg !== undefined) document.getElementById('autoBg').checked = !!p.auto_bg;
    if (p.depth_ai !== undefined) document.getElementById('depthAi').checked = !!p.depth_ai;

    aiBanner.style.display = 'block';
    aiSceneTitle.textContent = '✦ ' + data.scene_type;
    aiSceneSummary.textContent = data.summary;
  }

  renderBtn.onclick = async () => {
    if (!selectedFile) return;
    renderBtn.disabled = true;
    errorMsg.style.display = 'none';
    emptyState.style.display = 'none';
    resultBox.style.display = 'none';
    progressBox.style.display = 'block';
    barFill.style.width = '2%';
    phaseTxt.textContent = 'Envoi du fichier...';
    frameTxt.textContent = '';

    const fd = new FormData();
    fd.append('file', selectedFile);
    fd.append('build_mode', document.getElementById('buildMode').value);
    fd.append('aspect', document.getElementById('aspect').value);
    fd.append('quality', document.getElementById('quality').value);
    fd.append('duration', document.getElementById('duration').value);
    fd.append('fps', document.getElementById('fps').value);
    fd.append('cell_size', document.getElementById('cellSize').value);
    fd.append('bloom', document.getElementById('bloom').value);
    fd.append('saturation', document.getElementById('saturation').value);
    fd.append('threshold', document.getElementById('threshold').value);
    fd.append('depth_scale', document.getElementById('depthScale').value);
    fd.append('orbit', document.getElementById('orbit').value);
    fd.append('backend', document.getElementById('useGpu').checked ? 'auto' : 'cpu');
    fd.append('depth_ai', document.getElementById('depthAi').checked ? '1' : '0');
    fd.append('auto_bg', document.getElementById('autoBg').checked ? '1' : '0');
    fd.append('keep_audio', document.getElementById('keepAudio').checked ? '1' : '0');

    try {
      const res = await fetch('/api/render', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Erreur serveur');
      pollJob(data.job_id);
    } catch (err) {
      showError(err.message);
    }
  };

  async function pollJob(jobId) {
    try {
      const res = await fetch('/api/status/' + jobId);
      const st = await res.json();
      if (st.status === 'error') {
        showError(st.error || 'Erreur de rendu');
        return;
      }
      const pct = Math.round((st.progress || 0) * 100);
      barFill.style.width = Math.max(3, pct) + '%';
      phaseTxt.textContent = '● ' + (st.phase || 'rendering');
      frameTxt.textContent = st.total ? `${pct}% — frame ${st.frame}/${st.total}` : `${pct}%`;

      if (st.status === 'done') {
        progressBox.style.display = 'none';
        const videoUrl = '/api/result/' + jobId + '?t=' + Date.now();
        resultVideo.src = videoUrl;
        downloadBtn.href = videoUrl;
        resultBox.style.display = 'flex';
        renderBtn.disabled = false;
      } else {
        setTimeout(() => pollJob(jobId), 350);
      }
    } catch (err) {
      showError(err.message);
    }
  }

  function showError(msg) {
    progressBox.style.display = 'none';
    errorMsg.textContent = msg;
    errorMsg.style.display = 'block';
    renderBtn.disabled = false;
  }
</script>
</body>
</html>
"""


def compute_dimensions(aspect: str, quality: int) -> tuple[int, int]:
    if aspect == "16:9":
        h = quality
        w = int(round(quality * 16 / 9))
    elif aspect == "1:1":
        w = h = quality
    else:
        w = quality
        h = int(round(quality * 16 / 9))
    # Assurer des dimensions paires pour H.264 (yuv420p)
    w += w % 2
    h += h % 2
    return w, h


def run_job(job_id: str, args: SimpleNamespace) -> None:
    def on_progress(frame: int, total: int, phase: str) -> None:
        with JOBS_LOCK:
            if job_id in JOBS:
                JOBS[job_id]["frame"] = frame
                JOBS[job_id]["total"] = total
                JOBS[job_id]["progress"] = frame / max(total, 1)
                JOBS[job_id]["phase"] = phase

    try:
        generate_animation(args, progress_cb=on_progress)
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "done"
            JOBS[job_id]["progress"] = 1.0
    except BaseException as exc:
        traceback.print_exc()
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["error"] = str(exc)


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/" or path == "/index.html":
            badge = (
                f"GPU: {GPU_INFO['renderer']}"
                + (" · NVENC" if GPU_INFO.get("nvenc") else "")
                if GPU_INFO.get("gpu_available")
                else "Mode CPU"
            )
            body = HTML_PAGE.replace("__GPU_BADGE__", badge).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path.startswith("/api/status/"):
            job_id = path.rsplit("/", 1)[-1]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
            if not job:
                self._send_json({"error": "Job introuvable"}, 404)
                return
            self._send_json(job)
            return

        if path.startswith("/api/result/"):
            job_id = path.rsplit("/", 1)[-1]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
            if not job or job.get("status") != "done":
                self._send_json({"error": "Vidéo non prête"}, 404)
                return
            out_path = Path(job["output"])
            if not out_path.is_file():
                self._send_json({"error": "Fichier introuvable"}, 404)
                return
            data = out_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if self.path not in ("/api/render", "/api/analyze"):
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        ctype = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in ctype:
            self._send_json({"error": "multipart/form-data requis"}, 400)
            return

        # Lecture multipart via email.parser (compatible Python 3.13/3.14 sans module cgi)
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0 or content_length > 250 * 1024 * 1024:
            self._send_json({"error": "Fichier vide ou trop volumineux (max 250 Mo)"}, 400)
            return

        raw_body = self.rfile.read(content_length)
        from email.parser import BytesParser
        from email.policy import default

        header_bytes = f"Content-Type: {ctype}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
        msg = BytesParser(policy=default).parsebytes(header_bytes + raw_body)

        fields: Dict[str, str] = {}
        file_bytes: bytes | None = None
        filename = "upload.png"

        for part in msg.iter_parts():
            disp = part.get_content_disposition()
            name = part.get_param("name", header="content-disposition")
            if not name:
                continue
            if name == "file":
                filename = part.get_filename() or "upload.png"
                file_bytes = part.get_payload(decode=True)
            else:
                fields[name] = (part.get_payload(decode=True) or b"").decode("utf-8", errors="ignore").strip()

        if not file_bytes:
            self._send_json({"error": "Aucun fichier reçu"}, 400)
            return

        ext = Path(filename).suffix.lower() or ".png"
        if ext not in IMAGE_EXTS and ext not in VIDEO_EXTS:
            guessed = mimetypes.guess_extension(filename) or ".png"
            ext = guessed

        job_id = uuid.uuid4().hex[:12]
        in_path = WORK_DIR / f"{job_id}_in{ext}"
        in_path.write_bytes(file_bytes)

        if self.path == "/api/analyze":
            try:
                rec = analyze_and_recommend(in_path)
                self._send_json(rec)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 500)
            finally:
                in_path.unlink(missing_ok=True)
            return

        out_path = WORK_DIR / f"{job_id}_out.mp4"

        aspect = fields.get("aspect", "9:16")
        quality = int(fields.get("quality", "720"))
        width, height = compute_dimensions(aspect, quality)

        args = SimpleNamespace(
            input=str(in_path),
            output=str(out_path),
            width=width,
            height=height,
            fps=int(fields.get("fps", "30")),
            duration=float(fields.get("duration", "8")),
            cell_size=int(fields.get("cell_size", "6")),
            threshold=int(fields.get("threshold", "16")),
            saturation=float(fields.get("saturation", "1.30")),
            bloom=float(fields.get("bloom", "0.85")),
            font=None,
            build_mode=fields.get("build_mode", "smart"),
            auto_bg=fields.get("auto_bg", "1") == "1",
            depth_ai=fields.get("depth_ai", "1") == "1",
            depth_scale=float(fields.get("depth_scale", "0.65")),
            orbit=float(fields.get("orbit", "22")),
            backend=fields.get("backend", "auto"),
            encoder="auto" if fields.get("backend", "auto") != "cpu" else "cpu",
            keep_audio=fields.get("keep_audio", "1") == "1",
        )

        with JOBS_LOCK:
            JOBS[job_id] = {
                "status": "running",
                "progress": 0.0,
                "frame": 0,
                "total": 0,
                "phase": "initializing",
                "output": str(out_path),
            }

        t = threading.Thread(target=run_job, args=(job_id, args), daemon=True)
        t.start()
        self._send_json({"job_id": job_id})


def main() -> None:
    p = argparse.ArgumentParser(description="Lance l'interface web Glyph Video Animator.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    print(f"Glyph Video Animator Studio prêt sur : http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nArrêt du serveur.")
        server.server_close()


if __name__ == "__main__":
    main()
