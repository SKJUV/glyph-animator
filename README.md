# Glyph Video Animator

Transforme **n'importe quelle image ou vidéo** en une animation vidéo composée de glyphes/caractères lumineux avec le panneau de code HUD en direct (format vertical 9:16 par défaut, prêt pour Reels / TikTok / Shorts).

## Prérequis

- Python 3.9+
- `numpy` et `Pillow` :
  ```bash
  pip install numpy Pillow
  ```
- `ffmpeg` installé dans le `PATH`.

## Utilisation

### À partir d'une image
```bash
python3 glyph_animate.py mon_image.jpg -o animation.mp4
```

### À partir d'une vidéo (avec conservation de l'audio)
```bash
python3 glyph_animate.py ma_video.mp4 -o animation.mp4 --keep-audio
```

### Options principales

| Option | Défaut | Description |
|---|---|---|
| `-o, --output` | `glyph_output.mp4` | Fichier MP4 de sortie |
| `--width`, `--height` | `1080`, `1920` | Résolution (ex: `1920` x `1080` pour du paysage) |
| `--fps` | `30` | Images par seconde (`30` ou `60`) |
| `--duration` | `12` (image) / durée source (vidéo) | Durée totale en secondes |
| `--cell-size` | `8` | Largeur d'un glyphe en pixels (`5`–`6` = ultra-détaillé, `10` = caractères plus gros) |
| `--threshold` | `16` | Seuil de luminance (`0`–`255`) pour garder un fond noir pur |
| `--saturation` | `1.25` | Intensité des couleurs |
| `--bloom` | `0.85` | Intensité du halo lumineux (`0.0` pour désactiver) |
| `--no-hud` | `False` | Masquer le panneau terminal de code en bas |
| `--keep-audio` | `False` | Conserver l'audio d'une vidéo source |

## Phases de l'animation

1. **Forming structure (`0% → 28%`)** : les particules de glyphes tourbillonnent et convergent de bas en haut pour former le sujet.
2. **Typesetting surface (`28% → 52%`)** : les caractères se stabilisent selon la luminance locale de chaque pixel.
3. **Rendering (`52% → 72%`)** : respiration lumineuse, scintillement de caractères et lecture fluide (pour les vidéos) avec quelques étincelles flottantes.
4. **Releasing glyphs (`72% → 100%`)** : les caractères se détachent, s'élèvent avec une turbulence de vent et se dissolvent dans le noir.
