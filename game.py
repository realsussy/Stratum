#!/usr/bin/env python3
"""Stratum - a small voxel sandbox."""
import json
import math
import os
import random
import shutil
import subprocess
import time
from pathlib import Path

import moderngl
import numpy as np
import pygame

VERSION = "1.1"
SIZE, HEIGHT, CHUNK = 96, 40, 16
SAVE = Path.home() / ".local/share/stratum/worlds/world.json"

AIR, TURF, SOIL, ROCK, WOOD, LEAF, SAND, PLANK = range(8)
COLORS = {
    TURF: (0.36, 0.66, 0.30), SOIL: (0.48, 0.33, 0.21), ROCK: (0.52, 0.53, 0.56),
    WOOD: (0.40, 0.28, 0.16), LEAF: (0.18, 0.46, 0.24), SAND: (0.84, 0.77, 0.52),
    PLANK: (0.72, 0.55, 0.32),
}
NAMES = {TURF: "Turf", SOIL: "Soil", ROCK: "Rock", WOOD: "Wood",
         LEAF: "Leaves", SAND: "Sand", PLANK: "Planks"}


def generate(seed):
    rng = random.Random(seed)
    w = np.zeros((SIZE, HEIGHT, SIZE), np.uint8)
    p = [rng.uniform(0, 100) for _ in range(4)]
    for x in range(SIZE):
        for z in range(SIZE):
            h = int(14 + 4 * math.sin(x / 13 + p[0]) * math.cos(z / 17 + p[1])
                    + 2 * math.sin((x + z) / 7 + p[2]) + 3 * math.sin((x - z) / 23 + p[3]))
            w[x, :h - 3, z] = ROCK
            w[x, h - 3:h, z] = SOIL
            w[x, h, z] = SAND if h < 12 else TURF
    for _ in range(140):
        x, z = rng.randrange(3, SIZE - 3), rng.randrange(3, SIZE - 3)
        col = np.nonzero(w[x, :, z])[0]
        top = col[-1]
        if w[x, top, z] != TURF:
            continue
        trunk = top + rng.randint(4, 6)
        w[x - 2:x + 3, trunk - 1:trunk + 1, z - 2:z + 3] = LEAF
        w[x - 1:x + 2, trunk + 1:trunk + 2, z - 1:z + 2] = LEAF
        w[x, top + 1:trunk, z] = WOOD
    return w


# (normal, shade, four corners)
FACES = [
    ((1, 0, 0), 0.80, [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]),
    ((-1, 0, 0), 0.80, [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)]),
    ((0, 1, 0), 1.00, [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)]),
    ((0, -1, 0), 0.50, [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
    ((0, 0, 1), 0.65, [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]),
    ((0, 0, -1), 0.65, [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)]),
]
PALETTE = np.array([COLORS.get(i, (0, 0, 0)) for i in range(8)], np.float32)


def mesh_chunk(world, cx, cz):
    pad = np.pad(world, 1)
    x0, z0 = cx * CHUNK, cz * CHUNK
    core = world[x0:x0 + CHUNK, :, z0:z0 + CHUNK]
    out = []
    for (nx, ny, nz), shade, corners in FACES:
        near = pad[x0 + 1 + nx:x0 + 1 + nx + CHUNK, 1 + ny:1 + ny + HEIGHT,
                   z0 + 1 + nz:z0 + 1 + nz + CHUNK]
        cells = np.argwhere((core != AIR) & (near == AIR))
        if not len(cells):
            continue
        ids = core[tuple(cells.T)]
        quad = np.array(corners, np.float32)[[0, 1, 2, 0, 2, 3]]
        pos = (cells + (x0, 0, z0))[:, None, :] + quad[None]
        col = np.repeat((PALETTE[ids] * shade)[:, None, :], 6, axis=1)
        out.append(np.concatenate([pos, col], axis=2).astype(np.float32).reshape(-1, 6))
    return np.concatenate(out) if out else None


VS = """#version 330
uniform mat4 mvp; in vec3 pos; in vec3 color; out vec3 c; out vec3 wp;
void main(){ gl_Position = mvp * vec4(pos,1.0); c = color; wp = pos; }"""
FS = """#version 330
uniform vec3 eye; in vec3 c; in vec3 wp; out vec4 f;
void main(){
  vec3 n = normalize(cross(dFdx(wp), dFdy(wp)));
  vec3 cell = floor(wp * 8.0 - n * 0.01 * sign(dot(n, eye - wp)));
  float r = fract(sin(dot(cell, vec3(12.9898,78.233,37.719))) * 43758.5453);
  float fog = clamp((distance(wp, eye) - 40.0) / 45.0, 0.0, 1.0);
  f = vec4(mix(c * (0.88 + 0.22 * r), vec3(0.62,0.78,0.95), fog), 1.0);
}"""
HUD_VS = """#version 330
in vec2 pos; in vec3 color; out vec3 c;
void main(){ gl_Position = vec4(pos,0.0,1.0); c = color; }"""
HUD_FS = """#version 330
in vec3 c; out vec4 f; void main(){ f = vec4(c,1.0); }"""


OV_VS = """#version 330
out vec2 uv;
void main(){ uv = vec2(gl_VertexID % 2, gl_VertexID / 2); gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0); }"""
OV_FS = """#version 330
uniform sampler2D tex; in vec2 uv; out vec4 f; void main(){ f = texture(tex, uv); }"""


class Game:
    def __init__(self):
        os.environ["SDL_GRAB_KEYBOARD"] = "1"  # let Super+O reach the game
        pygame.init()
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK,
                                        pygame.GL_CONTEXT_PROFILE_CORE)
        pygame.display.set_mode((1280, 720), pygame.OPENGL | pygame.DOUBLEBUF)
        self.ctx = moderngl.create_context()
        self.prog = self.ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.hud = self.ctx.program(vertex_shader=HUD_VS, fragment_shader=HUD_FS)

        data = json.loads(SAVE.read_text()) if SAVE.exists() else {}
        self.seed = data.get("seed", random.randrange(10**9))
        self.edits = data.get("edits", {})
        self.world = generate(self.seed)
        for key, block in self.edits.items():
            self.world[tuple(map(int, key.split(",")))] = block
        self.meshes = {}
        for cx in range(SIZE // CHUNK):
            for cz in range(SIZE // CHUNK):
                self.rebuild(cx, cz)

        top = np.nonzero(self.world[48, :, 48])[0][-1]
        self.pos = np.array(data.get("pos", [48.5, top + 1.0, 48.5]), float)
        self.yaw, self.pitch, self.vy = 0.0, 0.0, 0.0
        self.ground = False
        self.slot = TURF
        self.ov = self.ctx.program(vertex_shader=OV_VS, fragment_shader=OV_FS)
        self.ov_vao = self.ctx.vertex_array(self.ov, [])
        self.font = pygame.font.SysFont("mojangles,dejavusans", 22)
        self.big = pygame.font.SysFont("mojangles,dejavusans", 40)
        self.overlay_open, self.buttons, self.message = False, [], ""
        self.shot, self.quit = False, False
        self.started = time.time()
        self.grab(True)

    def grab(self, on):
        self.grabbed = on
        pygame.event.set_grab(on)
        pygame.mouse.set_visible(not on)
        pygame.mouse.get_rel()

    def rebuild(self, cx, cz):
        old = self.meshes.pop((cx, cz), None)
        if old:
            old[1].release()
            old[0].release()
        verts = mesh_chunk(self.world, cx, cz)
        if verts is not None:
            vbo = self.ctx.buffer(verts.tobytes())
            vao = self.ctx.vertex_array(self.prog, [(vbo, "3f 3f", "pos", "color")])
            self.meshes[(cx, cz)] = (vbo, vao)

    def solid(self, x, y, z):
        if y >= HEIGHT:
            return False
        if not (0 <= x < SIZE and 0 <= z < SIZE) or y < 0:
            return True
        return self.world[x, y, z] != AIR

    def box(self, p):
        lo = (p[0] - 0.3, p[1], p[2] - 0.3)
        hi = (p[0] + 0.3, p[1] + 1.8, p[2] + 0.3)
        return [(x, y, z)
                for x in range(math.floor(lo[0]), math.floor(hi[0]) + 1)
                for y in range(math.floor(lo[1]), math.floor(hi[1]) + 1)
                for z in range(math.floor(lo[2]), math.floor(hi[2]) + 1)]

    def move(self, axis, amount):
        new = self.pos.copy()
        new[axis] += amount
        if any(self.solid(*c) for c in self.box(new)):
            if axis == 1:
                self.ground = amount < 0
                self.vy = 0.0
        else:
            self.pos = new
            if axis == 1:
                self.ground = False

    def look(self):
        cp = math.cos(self.pitch)
        return np.array([cp * math.sin(self.yaw), math.sin(self.pitch),
                         -cp * math.cos(self.yaw)])

    def edit(self, place):
        eye = self.pos + (0, 1.6, 0)
        d = self.look()
        prev = None
        for i in range(1, 300):
            cell = tuple(int(math.floor(v)) for v in eye + d * i * 0.02)
            x, y, z = cell
            if 0 <= x < SIZE and 0 <= y < HEIGHT and 0 <= z < SIZE and self.world[cell]:
                if place:
                    if prev is None or prev in self.box(self.pos):
                        return
                    cell, block = prev, self.slot
                else:
                    if y == 0:
                        return
                    block = AIR
                x, y, z = cell
                if not (0 <= x < SIZE and 0 <= y < HEIGHT and 0 <= z < SIZE):
                    return
                self.world[cell] = block
                self.edits[f"{x},{y},{z}"] = block
                cx, cz = x // CHUNK, z // CHUNK
                for a, b in {(cx, cz), ((x - 1) // CHUNK, cz), ((x + 1) // CHUNK, cz),
                             (cx, (z - 1) // CHUNK), (cx, (z + 1) // CHUNK)}:
                    if 0 <= a < SIZE // CHUNK and 0 <= b < SIZE // CHUNK:
                        self.rebuild(a, b)
                return
            prev = cell

    def draw(self, w, h):
        eye = self.pos + (0, 1.6, 0)
        f = self.look()
        r = np.array([math.cos(self.yaw), 0, math.sin(self.yaw)])
        u = np.cross(r, f)
        view = np.identity(4)
        view[0, :3], view[1, :3], view[2, :3] = r, u, -f
        view[:3, 3] = -view[:3, :3] @ eye
        t = 1 / math.tan(math.radians(70) / 2)
        near, far = 0.1, 200.0
        proj = np.array([[t * h / w, 0, 0, 0], [0, t, 0, 0],
                         [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
                         [0, 0, -1, 0]])
        self.ctx.clear(0.62, 0.78, 0.95)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.prog["mvp"].write((proj @ view).T.astype("f4").tobytes())
        self.prog["eye"].value = tuple(eye)
        for _, vao in self.meshes.values():
            vao.render()

        quads = []

        def rect(x, y, hw, hh, color):
            pts = [(x - hw, y - hh), (x + hw, y - hh), (x + hw, y + hh), (x - hw, y + hh)]
            for i in (0, 1, 2, 0, 2, 3):
                quads.extend((*pts[i], *color))

        a = h / w
        rect(0, 0, 0.018 * a, 0.003, (1, 1, 1))
        rect(0, 0, 0.003 * a, 0.018, (1, 1, 1))
        for i in range(1, 8):
            x = (i - 4) * 0.13 * a
            rect(x, -0.88, 0.055 * a, 0.055, (1, 1, 1) if i == self.slot else (0.15, 0.15, 0.15))
            rect(x, -0.88, 0.042 * a, 0.042, COLORS[i])
        self.ctx.disable(moderngl.DEPTH_TEST)
        vbo = self.ctx.buffer(np.array(quads, "f4").tobytes())
        vao = self.ctx.vertex_array(self.hud, [(vbo, "2f 3f", "pos", "color")])
        vao.render()
        vao.release()
        vbo.release()

    def toggle_overlay(self):
        self.overlay_open = not self.overlay_open
        self.message = ""
        self.grab(not self.overlay_open)

    def draw_overlay(self, w, h):
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        surf.fill((10, 14, 18, 185))

        def text(font, value, center):
            img = font.render(value, True, (255, 255, 255))
            surf.blit(img, img.get_rect(center=center))

        minutes = int(time.time() - self.started) // 60
        text(self.big, "Stratum", (w // 2, h // 2 - 170))
        text(self.font, f"{time.strftime('%H:%M')}    Session: {minutes} min",
             (w // 2, h // 2 - 120))
        self.buttons = []
        for i, (label, action) in enumerate((
                ("Resume", self.toggle_overlay), ("Screenshot", self.screenshot),
                ("Open OBS", self.obs), ("Save and quit", self.stop))):
            rect = pygame.Rect(0, 0, 320, 48)
            rect.center = (w // 2, h // 2 - 50 + i * 60)
            hover = rect.collidepoint(pygame.mouse.get_pos())
            pygame.draw.rect(surf, (95, 143, 78) if hover else (50, 61, 70), rect)
            text(self.font, label, rect.center)
            self.buttons.append((rect, action))
        text(self.font, self.message, (w // 2, h // 2 + 210))
        tex = self.ctx.texture((w, h), 4, pygame.image.tobytes(surf, "RGBA", True))
        tex.use()
        self.ctx.enable(moderngl.BLEND)
        self.ov_vao.render(moderngl.TRIANGLE_STRIP, vertices=4)
        self.ctx.disable(moderngl.BLEND)
        tex.release()

    def screenshot(self):
        self.shot = True

    def save_screenshot(self, w, h):
        folder = Path.home() / "Pictures/Stratum"
        folder.mkdir(parents=True, exist_ok=True)
        img = pygame.image.frombuffer(self.ctx.screen.read(viewport=(0, 0, w, h)), (w, h), "RGB")
        pygame.image.save(pygame.transform.flip(img, False, True),
                          str(folder / time.strftime("%Y%m%d-%H%M%S.png")))
        self.message = "Saved to Pictures/Stratum"
        self.shot = False

    def obs(self):
        if shutil.which("obs"):
            subprocess.Popen(["obs"])
            self.message = "Opening OBS"
        else:
            self.message = "Install OBS from the launcher's Settings"

    def stop(self):
        self.quit = True

    def save(self):
        SAVE.parent.mkdir(parents=True, exist_ok=True)
        tmp = SAVE.with_suffix(".tmp")
        tmp.write_text(json.dumps({"seed": self.seed, "edits": self.edits,
                                   "pos": self.pos.tolist()}))
        os.replace(tmp, SAVE)

    def run(self):
        clock = pygame.time.Clock()
        running = True
        while running:
            dt = min(clock.tick(60) / 1000, 0.05)
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    running = False
                elif e.type == pygame.KEYDOWN:
                    if (e.key == pygame.K_o and e.mod & pygame.KMOD_GUI) or e.key == pygame.K_F1:
                        self.toggle_overlay()
                    elif self.overlay_open:
                        if e.key == pygame.K_ESCAPE:
                            self.toggle_overlay()
                    elif e.key == pygame.K_ESCAPE:
                        self.grab(not self.grabbed)
                    elif pygame.K_1 <= e.key <= pygame.K_7:
                        self.slot = e.key - pygame.K_0
                elif e.type == pygame.MOUSEBUTTONDOWN:
                    if self.overlay_open:
                        if e.button == 1:
                            for rect, action in self.buttons:
                                if rect.collidepoint(e.pos):
                                    action()
                    elif not self.grabbed:
                        self.grab(True)
                    elif e.button in (1, 3):
                        self.edit(e.button == 3)
                elif e.type == pygame.MOUSEWHEEL:
                    self.slot = (self.slot - 1 - e.y) % 7 + 1

            if self.grabbed:
                dx, dy = pygame.mouse.get_rel()
                self.yaw += dx * 0.0025
                self.pitch = max(-1.55, min(1.55, self.pitch - dy * 0.0025))
                k = pygame.key.get_pressed()
                fwd = k[pygame.K_w] - k[pygame.K_s]
                side = k[pygame.K_d] - k[pygame.K_a]
                speed = (8 if k[pygame.K_LSHIFT] else 5) * dt / (math.hypot(fwd, side) or 1)
                s, c = math.sin(self.yaw), math.cos(self.yaw)
                self.move(0, (fwd * s + side * c) * speed)
                self.move(2, (-fwd * c + side * s) * speed)
                if k[pygame.K_SPACE] and self.ground:
                    self.vy = 8.0
                self.vy = max(self.vy - 24 * dt, -18)
                self.move(1, self.vy * dt)

            size = pygame.display.get_window_size()
            self.draw(*size)
            if self.shot:
                self.save_screenshot(*size)
            if self.overlay_open:
                self.draw_overlay(*size)
            running = running and not self.quit
            pygame.display.set_caption(f"Stratum {VERSION} - {NAMES[self.slot]}")
            pygame.display.flip()
        self.save()
        pygame.quit()


if __name__ == "__main__":
    Game().run()
