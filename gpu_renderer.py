#!/usr/bin/env python3
"""
Moteur de rendu 3D GPU (OpenGL 4.6 / GLSL via moderngl) pour Glyph Video Animator.
Rend jusqu'à 150 000+ glyphes 3D en une passe instanciée avec :
  - Vraie caméra 3D perspective + orbite cinématique
  - Z-buffer (occlusion 3D réelle des caractères)
  - Construction 3D volumétrique + dissolution curl-noise 3D dans le Vertex Shader
  - Bloom gaussien multi-passes HDR sur GPU
"""

from __future__ import annotations

import math
from typing import Optional

import moderngl
import numpy as np


GLYPH_VERTEX_SHADER = """
#version 330 core

// Quad unitaire [-0.5, 0.5]
in vec2 in_quad;

// Attributs par instance (1 par glyphe actif)
in vec3 in_home;      // position 3D (x, y, z)
in vec3 in_color;     // couleur RGB [0, 1]
in vec3 in_normal;    // normale 3D (nx, ny, nz)
in vec3 in_meta;      // (target_char_idx, appear_delay, drift_delay)
in vec2 in_extra;     // (seed, edge_mag)

uniform mat4 u_view;
uniform mat4 u_proj;
uniform float u_time;
uniform float u_progress;
uniform float u_glyph_w;
uniform float u_glyph_h;
uniform float u_ramp_max;
uniform int u_build_mode; // 0=smart, 1=swirl, 2=scan

out vec2 v_uv;
out float v_char_idx;
out vec3 v_color;
out float v_alpha;
out float v_depth_fade;

float sstep(float e0, float e1, float x) {
    float t = clamp((x - e0) / max(e1 - e0, 1e-5), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

vec3 curl3d(vec3 p, float t) {
    float x = sin(p.y * 3.2 + t * 2.1) * cos(p.z * 2.7 - t * 1.4);
    float y = sin(p.z * 3.1 + t * 1.8) * cos(p.x * 2.5 + t * 1.6);
    float z = sin(p.x * 2.9 - t * 2.3) * cos(p.y * 2.8 + t * 1.5);
    return vec3(x, y, z);
}

void main() {
    float target_idx = in_meta.x;
    float appear_d = in_meta.y;
    float drift_d = in_meta.z;
    float seed = in_extra.x;
    float edge_mag = in_extra.y;

    vec3 pos = in_home;
    vec3 col = in_color;
    float alpha = 1.0;
    float char_idx = target_idx;
    float scale_mult = 1.0;

    // Scintillement organique subtil
    float shimmer = 0.90 + 0.10 * sin(u_time * 7.2 + seed * 28.0);
    col *= shimmer;

    if (u_progress < 0.32) {
        // PHASE 1 : Construction 3D volumétrique
        float p1 = u_progress / 0.32;
        float reveal = sstep(0.0, 0.40, p1 - appear_d * 0.62);
        float inv = 1.0 - reveal;

        if (u_build_mode == 0) {
            // Smart : pousse depuis le squelette/normales 3D + montée organique
            float push = inv * inv * 0.38;
            pos -= in_normal * push;
            pos.y -= pow(inv, 1.5) * 0.32;
            pos.z -= inv * 0.45;
            pos.x += sin(seed * 18.0 + u_time * 3.5) * inv * 0.08;
        } else if (u_build_mode == 2) {
            // Scan matriciel 3D
            pos.y += inv * inv * 0.12;
            pos.z -= inv * 0.35;
        } else {
            // Tourbillon 3D
            float swirl = inv * inv * 0.55;
            float theta = seed * 6.28318 + inv * 3.4;
            pos.x += cos(theta) * swirl;
            pos.y += sin(theta) * swirl - pow(inv, 1.5) * 0.35;
            pos.z -= inv * 0.50;
        }

        float jitter = mod(floor(u_time * 26.0 + seed * 97.0), u_ramp_max) + 1.0;
        char_idx = (reveal > 0.72) ? target_idx : jitter;
        alpha = sstep(0.0, 0.30, reveal);

        // Front lumineux de construction
        float front = exp(-pow((reveal - 0.35) / 0.20, 2.0)) * 0.55;
        col *= (0.52 + 0.48 * reveal + front);
        scale_mult = 0.70 + 0.30 * reveal;

    } else if (u_progress < 0.74) {
        // PHASE 2 & 3 : Stabilisation + Respiration 3D
        if (u_progress < 0.50) {
            float p2 = (u_progress - 0.32) / 0.18;
            float lock = sstep(0.0, 0.65, p2 - seed * 0.35);
            float jitter = mod(floor(u_time * 22.0 + seed * 113.0), u_ramp_max) + 1.0;
            char_idx = mix(jitter, target_idx, lock);
        } else if (sin(u_time * 8.5 + seed * 120.0) > 0.94) {
            char_idx = clamp(target_idx + mod(floor(u_time * 14.0), 5.0) - 2.0, 1.0, u_ramp_max);
        }

        // Légère respiration 3D le long de la normale
        float breath = sin(u_time * 2.0 - length(in_home.xy) * 2.5);
        pos += in_normal * (breath * 0.012);
        col *= (0.95 + 0.08 * breath);

    } else {
        // PHASE 4 : Dissolution 3D + Curl Noise
        float p4 = (u_progress - 0.74) / 0.26;
        float age = max(p4 * 1.35 - drift_d * 0.62, 0.0);

        float push = 0.10 * age + 0.22 * age * age;
        vec3 wind = curl3d(in_home * 1.5 + vec3(seed * 4.0), u_time) * (0.24 * age);
        vec3 rise = vec3(0.0, 0.44 * pow(age, 1.40), 0.12 * age);

        pos += in_normal * push + wind + rise;
        alpha = (age > 0.0) ? (1.0 - sstep(0.15, 1.35, age)) : 1.0;

        if (age > 0.08) {
            char_idx = mod(floor(target_idx + age * 18.0), u_ramp_max) + 1.0;
            col *= (1.0 + 0.35 * min(age, 1.0));
        }
        scale_mult = 1.0 + 0.25 * min(age, 1.0);
    }

    // Passage en espace caméra + Billboarding 3D (glyphe toujours face à la caméra)
    vec4 view_pos = u_view * vec4(pos, 1.0);
    view_pos.xy += in_quad * vec2(u_glyph_w, u_glyph_h) * scale_mult;
    gl_Position = u_proj * view_pos;

    // Éclairage subtil basé sur la normale 3D + profondeur caméra
    vec3 light_dir = normalize(vec3(0.35, 0.55, 0.85));
    float ndotl = 0.75 + 0.30 * max(dot(normalize(in_normal), light_dir), 0.0);
    v_color = col * ndotl;

    // Légère atténuation des plans très reculés pour accentuer le relief 3D
    v_depth_fade = clamp(1.18 - (-view_pos.z - 1.8) * 0.18, 0.55, 1.15);
    v_alpha = alpha;
    v_char_idx = floor(clamp(char_idx, 0.0, u_ramp_max) + 0.5);
    v_uv = in_quad + 0.5;
    v_uv.y = 1.0 - v_uv.y; // Flip Y pour correspondre à l'atlas Pillow
}
"""

GLYPH_FRAGMENT_SHADER = """
#version 330 core

uniform sampler2D u_atlas;
uniform float u_num_chars;

in vec2 v_uv;
in float v_char_idx;
in vec3 v_color;
in float v_alpha;
in float v_depth_fade;

out vec4 fragColor;

void main() {
    if (v_alpha < 0.02 || v_char_idx < 0.5) {
        discard;
    }
    float u = (v_char_idx + clamp(v_uv.x, 0.02, 0.98)) / u_num_chars;
    float g = texture(u_atlas, vec2(u, clamp(v_uv.y, 0.02, 0.98))).r;
    if (g < 0.06) {
        discard;
    }
    vec3 rgb = v_color * v_depth_fade * g * v_alpha;
    fragColor = vec4(rgb, g * v_alpha);
}
"""

FULLSCREEN_VS = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

BLUR_FS = """
#version 330 core
uniform sampler2D u_tex;
uniform vec2 u_dir;
in vec2 v_uv;
out vec4 fragColor;

void main() {
    // Noyau gaussien 9-tap séparable
    float w0 = 0.227027;
    float w1 = 0.1945946;
    float w2 = 0.1216216;
    float w3 = 0.054054;
    float w4 = 0.016216;

    vec3 acc = texture(u_tex, v_uv).rgb * w0;
    acc += texture(u_tex, v_uv + u_dir * 1.0).rgb * w1;
    acc += texture(u_tex, v_uv - u_dir * 1.0).rgb * w1;
    acc += texture(u_tex, v_uv + u_dir * 2.0).rgb * w2;
    acc += texture(u_tex, v_uv - u_dir * 2.0).rgb * w2;
    acc += texture(u_tex, v_uv + u_dir * 3.0).rgb * w3;
    acc += texture(u_tex, v_uv - u_dir * 3.0).rgb * w3;
    acc += texture(u_tex, v_uv + u_dir * 4.0).rgb * w4;
    acc += texture(u_tex, v_uv - u_dir * 4.0).rgb * w4;
    fragColor = vec4(acc, 1.0);
}
"""

COMPOSITE_FS = """
#version 330 core
uniform sampler2D u_scene;
uniform sampler2D u_bloom;
uniform float u_bloom_strength;
in vec2 v_uv;
out vec4 fragColor;

void main() {
    // Flip Y final pour lecture OpenGL -> FFmpeg (haut en bas)
    vec2 uv = vec2(v_uv.x, 1.0 - v_uv.y);
    vec3 scene = texture(u_scene, uv).rgb;
    vec3 bloom = texture(u_bloom, uv).rgb;
    vec3 col = scene + bloom * u_bloom_strength;
    // Tone mapping doux pour éviter la saturation brutale au blanc
    col = col / (1.0 + col * 0.22);
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""


def perspective_matrix(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def look_at_matrix(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f = f / (np.linalg.norm(f) + 1e-8)
    s = np.cross(f, up)
    s = s / (np.linalg.norm(s) + 1e-8)
    u = np.cross(s, f)

    m = np.eye(4, dtype=np.float32)
    m[0, 0:3] = s
    m[1, 0:3] = u
    m[2, 0:3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


def create_gpu_context() -> moderngl.Context:
    """Crée un contexte OpenGL headless sur le GPU (EGL en priorité sur Linux)."""
    for kwargs in ({"backend": "egl"}, {}):
        try:
            return moderngl.create_standalone_context(**kwargs)
        except Exception:
            continue
    raise RuntimeError("Impossible de créer un contexte OpenGL GPU.")


class GPUGlyphRenderer:
    """Rendu 3D instancié + Bloom multi-passes HDR entièrement sur GPU."""

    def __init__(self, width: int, height: int, atlas: np.ndarray, bloom_strength: float = 0.85):
        self.w = width
        self.h = height
        self.bloom_strength = bloom_strength
        self.ctx = create_gpu_context()
        self.renderer_name = self.ctx.info.get("GL_RENDERER", "OpenGL GPU")

        self.num_chars, self.cell_h, self.cell_w = atlas.shape

        # Texture strip horizontale (N * cell_w, cell_h) en R8
        strip = atlas.transpose(1, 0, 2).reshape(self.cell_h, self.num_chars * self.cell_w)
        strip_u8 = np.clip(strip * 255.0, 0, 255).astype(np.uint8)
        self.atlas_tex = self.ctx.texture((self.num_chars * self.cell_w, self.cell_h), 1, strip_u8.tobytes())
        self.atlas_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.atlas_tex.repeat_x = False
        self.atlas_tex.repeat_y = False

        # Shaders
        self.prog_glyph = self.ctx.program(
            vertex_shader=GLYPH_VERTEX_SHADER,
            fragment_shader=GLYPH_FRAGMENT_SHADER,
        )
        self.prog_blur = self.ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader=BLUR_FS)
        self.prog_comp = self.ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader=COMPOSITE_FS)

        # Quad géométrie pour chaque glyphe (2 triangles)
        quad = np.array(
            [-0.5, -0.5, 0.5, -0.5, -0.5, 0.5, -0.5, 0.5, 0.5, -0.5, 0.5, 0.5],
            dtype=np.float32,
        )
        self.vbo_quad = self.ctx.buffer(quad.tobytes())

        # Quad plein écran pour post-processing
        fs_quad = np.array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1], dtype=np.float32)
        self.vbo_fs = self.ctx.buffer(fs_quad.tobytes())
        self.vao_blur = self.ctx.simple_vertex_array(self.prog_blur, self.vbo_fs, "in_pos")
        self.vao_comp = self.ctx.simple_vertex_array(self.prog_comp, self.vbo_fs, "in_pos")

        # Framebuffers : scène HDR + 2 ping-pong bloom (1/2 res) + sortie RGB8
        self.tex_scene = self.ctx.texture((width, height), 4, dtype="f2")
        self.tex_scene.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.rbo_depth = self.ctx.depth_renderbuffer((width, height))
        self.fbo_scene = self.ctx.framebuffer([self.tex_scene], self.rbo_depth)

        bw, bh = max(1, width // 2), max(1, height // 2)
        self.bw, self.bh = bw, bh
        self.tex_b1 = self.ctx.texture((bw, bh), 4, dtype="f2")
        self.tex_b2 = self.ctx.texture((bw, bh), 4, dtype="f2")
        for t in (self.tex_b1, self.tex_b2):
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = False
            t.repeat_y = False
        self.fbo_b1 = self.ctx.framebuffer([self.tex_b1])
        self.fbo_b2 = self.ctx.framebuffer([self.tex_b2])

        self.tex_out = self.ctx.texture((width, height), 3)
        self.fbo_out = self.ctx.framebuffer([self.tex_out])

        self.vbo_inst: Optional[moderngl.Buffer] = None
        self.vao_glyph: Optional[moderngl.VertexArray] = None
        self.instance_count = 0

        self.proj = perspective_matrix(42.0, width / max(height, 1), 0.1, 20.0)

    def upload_instances(self, instance_data: np.ndarray) -> None:
        """Upload les données d'instances (N, 14) float32 vers le GPU."""
        data = np.ascontiguousarray(instance_data, dtype=np.float32)
        self.instance_count = len(data)
        if self.instance_count == 0:
            return

        byte_size = data.nbytes
        if self.vbo_inst is None or self.vbo_inst.size < byte_size:
            if self.vao_glyph is not None:
                self.vao_glyph.release()
            if self.vbo_inst is not None:
                self.vbo_inst.release()
            self.vbo_inst = self.ctx.buffer(reserve=max(byte_size, 1024))
            self.vao_glyph = self.ctx.vertex_array(
                self.prog_glyph,
                [
                    (self.vbo_quad, "2f", "in_quad"),
                    (
                        self.vbo_inst,
                        "3f 3f 3f 3f 2f /i",
                        "in_home",
                        "in_color",
                        "in_normal",
                        "in_meta",
                        "in_extra",
                    ),
                ],
            )
        self.vbo_inst.write(data.tobytes())

    def render_frame(
        self,
        t: float,
        progress: float,
        glyph_w_world: float,
        glyph_h_world: float,
        orbit_deg: float = 20.0,
        build_mode_id: int = 0,
    ) -> bytes:
        """Rend une frame 3D complète + Bloom sur le GPU et retourne les octets RGB24."""
        # Caméra 3D orbitale cinématique ultra-fluide (ease-in-out sur la durée)
        orbit_rad = math.radians(orbit_deg)
        # Courbe douce : quasi de face au début, orbite gracieuse au cœur, léger recul à la dissolution
        ease_env = math.sin(min(max(progress, 0.0), 1.0) * math.pi) ** 0.75
        phase_angle = (progress - 0.12) * math.pi * 1.65
        yaw = math.sin(phase_angle) * orbit_rad * ease_env
        pitch = math.sin(phase_angle * 0.65 + 0.4) * (orbit_rad * 0.30) * ease_env
        # Micro dolly-in pendant la révélation puis recul doux à la dissolution
        cam_dist = 2.95 - 0.28 * math.sin(min(max(progress, 0.0), 1.0) * math.pi) + 0.14 * max(0.0, (progress - 0.74) / 0.26) ** 2

        eye = np.array(
            [
                cam_dist * math.sin(yaw) * math.cos(pitch),
                cam_dist * math.sin(pitch),
                cam_dist * math.cos(yaw) * math.cos(pitch),
            ],
            dtype=np.float32,
        )
        view = look_at_matrix(
            eye,
            np.array([0.0, 0.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
        )

        # 1. Passe Scène 3D (avec Z-buffer réel)
        self.fbo_scene.use()
        self.ctx.viewport = (0, 0, self.w, self.h)
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.BLEND)

        if self.instance_count > 0 and self.vao_glyph is not None:
            self.atlas_tex.use(location=0)
            self.prog_glyph["u_atlas"].value = 0
            self.prog_glyph["u_num_chars"].value = float(self.num_chars)
            self.prog_glyph["u_ramp_max"].value = float(self.num_chars - 1)
            self.prog_glyph["u_view"].write(view.T.tobytes())
            self.prog_glyph["u_proj"].write(self.proj.T.tobytes())
            self.prog_glyph["u_time"].value = float(t)
            self.prog_glyph["u_progress"].value = float(progress)
            self.prog_glyph["u_glyph_w"].value = float(glyph_w_world)
            self.prog_glyph["u_glyph_h"].value = float(glyph_h_world)
            self.prog_glyph["u_build_mode"].value = int(build_mode_id)
            self.vao_glyph.render(moderngl.TRIANGLES, instances=self.instance_count)

        # 2. Passe Bloom GPU (2 itérations séparables H + V)
        self.ctx.disable(moderngl.DEPTH_TEST)
        if self.bloom_strength > 0.0:
            self.ctx.viewport = (0, 0, self.bw, self.bh)
            # Première passe depuis tex_scene -> fbo_b1 (H) -> fbo_b2 (V)
            self.fbo_b1.use()
            self.tex_scene.use(location=0)
            self.prog_blur["u_tex"].value = 0
            self.prog_blur["u_dir"].value = (1.5 / self.bw, 0.0)
            self.vao_blur.render(moderngl.TRIANGLES)

            self.fbo_b2.use()
            self.tex_b1.use(location=0)
            self.prog_blur["u_dir"].value = (0.0, 1.5 / self.bh)
            self.vao_blur.render(moderngl.TRIANGLES)

            # Seconde passe pour un halo large et cinématique
            self.fbo_b1.use()
            self.tex_b2.use(location=0)
            self.prog_blur["u_dir"].value = (2.8 / self.bw, 0.0)
            self.vao_blur.render(moderngl.TRIANGLES)

            self.fbo_b2.use()
            self.tex_b1.use(location=0)
            self.prog_blur["u_dir"].value = (0.0, 2.8 / self.bh)
            self.vao_blur.render(moderngl.TRIANGLES)

        # 3. Passe Composite Finale -> RGB8
        self.fbo_out.use()
        self.ctx.viewport = (0, 0, self.w, self.h)
        self.tex_scene.use(location=0)
        self.tex_b2.use(location=1)
        self.prog_comp["u_scene"].value = 0
        self.prog_comp["u_bloom"].value = 1
        self.prog_comp["u_bloom_strength"].value = float(self.bloom_strength)
        self.vao_comp.render(moderngl.TRIANGLES)

        return self.fbo_out.read(components=3)

    def release(self) -> None:
        self.ctx.release()
