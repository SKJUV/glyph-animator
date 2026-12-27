import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

import glyph_animate


def test_cli_help():
    res = subprocess.run(
        [sys.executable, str(Path(glyph_animate.__file__)), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert "glyph" in res.stdout.lower() or "animation" in res.stdout.lower()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_cpu_render_synthetic_image(tmp_path: Path):
    img_path = tmp_path / "sample.png"
    out_path = tmp_path / "out.mp4"

    img = Image.new("RGB", (64, 64), (10, 10, 10))
    for y in range(16, 48):
        for x in range(16, 48):
            img.putpixel((x, y), (80, 220, 255))
    img.save(img_path)

    args = SimpleNamespace(
        input=str(img_path),
        output=str(out_path),
        width=64,
        height=64,
        fps=10,
        duration=0.4,
        cell_size=8,
        threshold=16,
        auto_bg=True,
        depth_ai=False,
        depth_scale=0.5,
        orbit=10.0,
        backend="cpu",
        encoder="cpu",
        saturation=1.2,
        bloom=0.5,
        font=None,
        build_mode="smart",
        auto=False,
        keep_audio=False,
    )
    glyph_animate.generate_animation(args)
    assert out_path.exists()
    assert out_path.stat().st_size > 500
