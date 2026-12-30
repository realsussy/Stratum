#!/usr/bin/env python3
"""Stratum - a small voxel sandbox."""
import json
import math
import os
import queue
import socket
import sys
import threading
import random
import shutil
import subprocess
import time
from pathlib import Path

import moderngl
import numpy as np
import pygame

VERSION = "1.4"
SIZE, HEIGHT, CHUNK = 96, 40, 16
SAVE = Path.home() / ".local/share/stratum/worlds/world2.json"
OLD_SAVE = SAVE.with_name("world.json")

AIR, TURF, SOIL, ROCK, WOOD, LEAF, SAND, PLANK = range(8)
COLORS = {
    TURF: (0.36, 0.66, 0.30), SOIL: (0.48, 0.33, 0.21), ROCK: (0.52, 0.53, 0.56),
    WOOD: (0.40, 0.28, 0.16), LEAF: (0.18, 0.46, 0.24), SAND: (0.84, 0.77, 0.52),
    PLANK: (0.72, 0.55, 0.32),
}
NAMES = {TURF: "Turf", SOIL: "Soil", ROCK: "Rock", WOOD: "Wood",
         LEAF: "Leaves", SAND: "Sand", PLANK: "Planks"}

SETTINGS = SAVE.parent.parent / "settings.json"
ACTIONS = [("forward", "Forward"), ("back", "Back"), ("left", "Left"), ("right", "Right"),
           ("jump", "Jump / up"), ("sprint", "Sprint / down"), ("break", "Break"),
           ("place", "Place"), ("build", "Build menu"), ("fly", "Toggle flying"), ("inventory", "Inventory")]
DEFAULT_BINDS = {
    "forward": ["key", pygame.K_w], "back": ["key", pygame.K_s], "left": ["key", pygame.K_a],
    "right": ["key", pygame.K_d], "jump": ["key", pygame.K_SPACE],
    "sprint": ["key", pygame.K_LSHIFT], "break": ["mouse", 1], "place": ["mouse", 3],
    "build": ["key", pygame.K_b], "fly": ["key", pygame.K_f],
    "inventory": ["key", pygame.K_e]}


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
for _i, (_name, _color) in enumerate((
        ("Brick", (0.70, 0.30, 0.24)), ("Cobble", (0.40, 0.42, 0.45)),
        ("Snow", (0.93, 0.95, 0.98)), ("Ice", (0.62, 0.82, 0.95)),
        ("Gold", (0.95, 0.76, 0.22)), ("Red", (0.82, 0.18, 0.18)),
        ("Blue", (0.20, 0.36, 0.80)), ("Purple", (0.52, 0.28, 0.68)),
        ("Black", (0.12, 0.12, 0.14))), 8):
    NAMES[_i], COLORS[_i] = _name, _color
PALETTE = np.array([COLORS.get(i, (0, 0, 0)) for i in range(len(COLORS) + 1)], np.float32)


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
        order = [0, 1, 2, 0, 2, 3]
        base = cells + (x0 + 1 + nx, 1 + ny, z0 + 1 + nz)
        t1, t2 = [a for a in range(3) if (nx, ny, nz)[a] == 0]
        light = []
        for corner in corners:
            d1, d2 = np.zeros(3, int), np.zeros(3, int)
            d1[t1], d2[t2] = 2 * corner[t1] - 1, 2 * corner[t2] - 1
            hits = sum((pad[tuple((base + d).T)] != AIR).astype(np.float32)
                       for d in (d1, d2, d1 + d2))
            light.append(1.0 - 0.17 * hits)
        light = np.stack(light, axis=1)[:, order]
        quad = np.array(corners, np.float32)[order]
        pos = (cells + (x0, 0, z0))[:, None, :] + quad[None]
        col = PALETTE[ids][:, None, :] * (shade * light)[:, :, None]
        mat = np.repeat(ids[:, None, None], 6, axis=1)
        out.append(np.concatenate([pos, col, mat], axis=2).astype(np.float32).reshape(-1, 7))
    return np.concatenate(out) if out else None


VS = """#version 330
uniform mat4 mvp; in vec3 pos; in vec3 color; in float mat;
out vec3 c; out vec3 wp; out float m;
void main(){ gl_Position = mvp * vec4(pos,1.0); c = color; wp = pos; m = mat; }"""
FS = """#version 330
uniform vec3 eye; in vec3 c; in vec3 wp; in float m; out vec4 f;
float hash(vec3 p){ return fract(sin(dot(p, vec3(12.9898,78.233,37.719))) * 43758.5453); }
void main(){
  vec3 n = normalize(cross(dFdx(wp), dFdy(wp)));
  if (dot(n, eye - wp) < 0.0) n = -n;
  vec3 q = wp - n * 0.01;
  vec3 b = fract(q);
  vec2 uv = abs(n.y) > 0.5 ? b.xz : (abs(n.x) > 0.5 ? b.zy : b.xy);
  int id = int(m + 0.5);
  float fine = hash(floor(q * 16.0)), coarse = hash(floor(q * 4.0));
  vec3 col = c * (0.86 + 0.20 * fine + 0.08 * coarse);
  if (id == 1 && n.y < 0.5 && b.y < 0.72 + 0.2 * hash(floor(q * 16.0).xzx))
    col *= vec3(1.33, 0.50, 0.70);
  if (id == 3 || id == 9) col *= 0.80 + 0.35 * coarse;
  if (id == 4) col *= abs(n.y) > 0.5 ? 0.8 + 0.3 * step(0.5, fract(length(uv - 0.5) * 7.0))
                                     : 0.75 + 0.4 * hash(floor(vec3(uv.x * 8.0, 1.0, 2.0)));
  if (id == 5) col *= 0.60 + 0.70 * hash(floor(q * 8.0));
  if (id == 7 && fract(uv.y * 4.0) < 0.1) col *= 0.6;
  if (id == 8 && (fract(uv.y * 4.0) < 0.12 ||
      fract(uv.x * 2.0 + 0.5 * floor(uv.y * 4.0)) < 0.06)) col = vec3(0.75) * c.r;
  if (n.y > 0.5) col *= vec3(1.08, 1.03, 0.94); else col *= vec3(0.94, 0.97, 1.06);
  float fog = clamp((distance(wp, eye) - 35.0) / 55.0, 0.0, 1.0);
  f = vec4(mix(col, vec3(0.72,0.82,0.92), fog), 1.0);
}"""
SKY_VS = """#version 330
out vec2 p;
void main(){ p = vec2(gl_VertexID % 2, gl_VertexID / 2) * 2.0 - 1.0; gl_Position = vec4(p, 0.0, 1.0); }"""
SKY_FS = """#version 330
uniform mat4 inv; uniform float time; in vec2 p; out vec4 f;
float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1,311.7))) * 43758.5453); }
float noise(vec2 p){ vec2 i = floor(p), u = fract(p); u = u*u*(3.0-2.0*u);
  return mix(mix(hash(i), hash(i+vec2(1,0)), u.x), mix(hash(i+vec2(0,1)), hash(i+vec2(1,1)), u.x), u.y); }
void main(){
  vec4 r = inv * vec4(p, 1.0, 1.0); vec3 d = normalize(r.xyz / r.w);
  vec3 col = mix(vec3(0.72,0.82,0.92), vec3(0.27,0.49,0.83), pow(max(d.y, 0.0), 0.5));
  float s = max(dot(d, normalize(vec3(0.4,0.6,-0.5))), 0.0);
  col += vec3(1.0,0.9,0.7) * (pow(s, 800.0) * 1.5 + pow(s, 12.0) * 0.18);
  if (d.y > 0.02) {
    vec2 q = d.xz / d.y * 2.0 + time * 0.02;
    float k = 0.55*noise(q) + 0.3*noise(q*2.3) + 0.15*noise(q*5.1);
    col = mix(col, vec3(0.97), smoothstep(0.52, 0.75, k) * smoothstep(0.02, 0.2, d.y));
  }
  f = vec4(col, 1.0);
}"""
OV_VS = """#version 330
out vec2 uv;
void main(){ uv = vec2(gl_VertexID % 2, gl_VertexID / 2); gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0); }"""
OV_FS = """#version 330
uniform sampler2D tex; in vec2 uv; out vec4 f; void main(){ f = texture(tex, uv); }"""


PORT = 25599
SKIN_FILE = SAVE.parent.parent / "skin.png"


def default_skin():
    cells = [None] * 288
    for y in range(24):
        for x in range(12):
            color = None
            if y < 8 and 2 <= x < 10:
                color = "#4a3020" if y < 2 else "#dda880"
                if y == 4 and x in (4, 7):
                    color = "#26324a"
            elif 8 <= y < 16:
                color = "#4f8f5a" if 3 <= x < 9 else "#dda880"
            elif y >= 16 and 3 <= x < 9:
                color = "#36445e"
            cells[y * 12 + x] = color
    return cells


def load_skin():
    try:
        img = pygame.image.load(str(SKIN_FILE))
        if img.get_size() != (12, 24):
            return default_skin()
        pixels = [img.get_at((x, y)) for y in range(24) for x in range(12)]
        return ["#%02x%02x%02x" % (p.r, p.g, p.b) if p.a > 127 else None for p in pixels]
    except (pygame.error, FileNotFoundError):
        return default_skin()


def rgb(color):
    return tuple(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))


def clean_skin(cells):
    try:
        assert len(cells) == 288
        return [None if c is None else "#%02x%02x%02x" % tuple(round(v * 255) for v in rgb(c))
                for c in cells]
    except (AssertionError, TypeError, ValueError):
        return default_skin()


class Peer:
    """One connection. Sending and receiving run in threads so the game never stalls."""

    def __init__(self, sock, pid, inbox, limit):
        sock.settimeout(None)
        self.sock, self.pid, self.inbox, self.limit = sock, pid, inbox, limit
        self.out = queue.Queue(2000)
        threading.Thread(target=self.read, daemon=True).start()
        threading.Thread(target=self.write, daemon=True).start()

    def read(self):
        try:
            stream = self.sock.makefile("rb")
            while True:
                line = stream.readline(self.limit)
                if not line.endswith(b"\n"):
                    break
                self.inbox.put((self.pid, json.loads(line)))
        except (OSError, ValueError, RecursionError):
            pass
        self.inbox.put((self.pid, None))

    def write(self):
        try:
            while True:
                self.sock.sendall(self.out.get())
        except OSError:
            self.close()

    def send(self, message):
        try:
            self.out.put_nowait((json.dumps(message) + "\n").encode())
        except queue.Full:
            self.close()

    def close(self):
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


def serve(inbox, peers):
    server = socket.create_server(("", PORT))

    def accept():
        next_id = 1
        while True:
            sock, _ = server.accept()
            if len(peers) >= 8:
                sock.close()
                continue
            peers[next_id] = Peer(sock, next_id, inbox, 65536)
            next_id += 1
    threading.Thread(target=accept, daemon=True).start()


def connect(address, hello, inbox):
    try:
        sock = socket.create_connection((address, PORT), timeout=8)
        sock.sendall((json.dumps(hello) + "\n").encode())
        line = sock.makefile("rb", buffering=0).readline(16_000_000)
        welcome = json.loads(line)
        assert welcome["t"] == "welcome", welcome.get("reason")
    except (OSError, ValueError, KeyError, AssertionError) as error:
        sys.exit(f"Could not join {address}: {error}")
    return Peer(sock, 0, inbox, 1_000_000), welcome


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

        def option(flag, fallback=None):
            return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv[:-1] else fallback
        self.join, self.hosting = option("--join"), "--host" in sys.argv
        self.name = option("--name", "Player")[:16]
        self.skin = load_skin()
        self.inbox, self.peers, self.players = queue.Queue(), {}, {}
        self.my_id, self.sent, welcome = 0, 0.0, None
        src = SAVE if SAVE.exists() else OLD_SAVE
        data = json.loads(src.read_text()) if src.exists() and not self.join else {}
        if self.join:
            self.peers[0], welcome = connect(self.join, {
                "t": "hello", "name": self.name, "skin": self.skin, "version": VERSION}, self.inbox)
            self.my_id = welcome["id"]
            data = {"seed": welcome["seed"], "edits": welcome["edits"], "mode": welcome["mode"]}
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
        self.hotbar, self.index = list(range(1, 8)), 0
        self.screen, self.ui_key, self.ui_tex = None, None, None
        self.hand_block, self.hand = None, None
        self.swing, self.walk = 0.0, 0.0
        self.ov = self.ctx.program(vertex_shader=OV_VS, fragment_shader=OV_FS)
        self.sky = self.ctx.program(vertex_shader=SKY_VS, fragment_shader=SKY_FS)
        self.sky_vao = self.ctx.vertex_array(self.sky, [])
        self.ov_vao = self.ctx.vertex_array(self.ov, [])
        self.font = pygame.font.SysFont("mojangles,dejavusans", 22)
        self.big = pygame.font.SysFont("mojangles,dejavusans", 40)
        self.sounds = self.make_sounds()
        prefs = json.loads(SETTINGS.read_text()) if SETTINGS.exists() else {}
        self.reset_controls()
        self.binds.update(prefs.get("binds", {}))
        self.muted = prefs.get("muted", False)
        self.mode, self.inv = data.get("mode", "creative"), data.get("inv", {})
        self.rules = {"flying": True, "fast": False, "moon": False, **data.get("rules", {})}
        self.flying, self.waiting, self.confirm, self.arm = False, None, False, None
        self.buttons, self.message = [], ""
        self.shot, self.quit = False, False
        self.started = time.time()
        self.icons = self.make_icons()
        for pid, name, skin in (welcome["players"] if welcome else []):
            self.add_player(pid, str(name)[:16], clean_skin(skin))
        if self.hosting:
            try:
                serve(self.inbox, self.peers)
            except OSError as error:
                sys.exit(f"Could not host: {error}")
        self.grab(True)

    def grab(self, on):
        self.grabbed = on
        pygame.event.set_grab(on)
        pygame.mouse.set_visible(not on)
        if hasattr(pygame.mouse, "set_relative_mode"):
            pygame.mouse.set_relative_mode(on)
        pygame.mouse.get_rel()

    def rebuild(self, cx, cz):
        old = self.meshes.pop((cx, cz), None)
        if old:
            old[1].release()
            old[0].release()
        verts = mesh_chunk(self.world, cx, cz)
        if verts is not None:
            vbo = self.ctx.buffer(verts.tobytes())
            vao = self.ctx.vertex_array(self.prog, [(vbo, "3f 3f 1f", "pos", "color", "mat")])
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
                    if self.mode == "survival" and not self.inv.get(str(self.slot)):
                        return
                    cell, block = prev, self.slot
                else:
                    if y == 0:
                        return
                    block = AIR
                x, y, z = cell
                if not (0 <= x < SIZE and 0 <= y < HEIGHT and 0 <= z < SIZE):
                    return
                old = int(self.world[cell])
                if self.mode == "survival":
                    item = str(block or old)
                    self.inv[item] = self.inv.get(item, 0) + (-1 if block else 1)
                kind = block or old
                material = ("wood" if kind in (WOOD, PLANK) else
                            "soft" if kind in (TURF, SOIL, LEAF, SAND, 10) else "stone")
                self.sound(material + ("place" if block else "break"))
                self.apply(cell, block)
                self.broadcast({"t": "edit", "edit": [*cell, block]})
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
        self.ctx.clear(0.72, 0.82, 0.92)
        self.ctx.disable(moderngl.DEPTH_TEST)
        turn = view.copy()
        turn[:3, 3] = 0
        self.sky["inv"].write(np.linalg.inv(proj @ turn).T.astype("f4").tobytes())
        self.sky["time"].value = time.time() - self.started
        self.sky_vao.render(moderngl.TRIANGLE_STRIP, vertices=4)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.prog["mvp"].write((proj @ view).T.astype("f4").tobytes())
        self.prog["eye"].value = tuple(eye)
        for _, vao in self.meshes.values():
            vao.render()
        self.draw_players(proj @ view, eye)
        self.draw_hand(proj)

    @property
    def slot(self):
        return self.hotbar[self.index]

    def sound(self, name="click"):
        if name in self.sounds and not self.muted:
            self.sounds[name].play()

    def make_sounds(self):
        try:  # generated here, so no sound files are needed
            pygame.mixer.init(44100, -16, 1)
            channels = pygame.mixer.get_init()[2]
            rng = np.random.default_rng(1)

            def make(wave):
                wave = (wave / np.abs(wave).max() * 12000).astype(np.int16)
                if channels > 1:
                    wave = np.repeat(wave[:, None], channels, axis=1)
                return pygame.sndarray.make_sound(np.ascontiguousarray(wave))
            t = np.arange(1800) / 44100
            sounds = {"click": make(np.sin(2 * math.pi * 900 * t) * np.exp(-t * 160))}
            for material, smooth in (("stone", 3), ("wood", 10), ("soft", 28)):
                for action, length, decay in (("break", 9000, 22), ("place", 3500, 70)):
                    noise = np.convolve(rng.uniform(-1, 1, length), np.ones(smooth) / smooth, "same")
                    sounds[material + action] = make(noise * np.exp(-np.arange(length) / 44100 * decay))
            return sounds
        except pygame.error:
            return {}

    def goto(self, name):
        self.screen, self.message, self.waiting, self.confirm = name, "", None, False
        self.ui_key = None
        self.grab(name is None)

    def open(self, name):
        self.goto(None if self.screen == name else name)
        self.sound()

    def resume(self):
        self.goto(None)

    def pick(self, block):
        self.hotbar[self.index] = block
        self.resume()

    def mute(self):
        self.muted = not self.muted

    def set_mode(self):
        self.mode = "survival" if self.mode == "creative" else "creative"
        self.flying = False

    def flip(self, name):
        self.rules[name] = not self.rules[name]
        self.flying = self.flying and self.rules["flying"]

    def new_world(self):
        if self.join or self.hosting:
            self.message = "Not available in multiplayer"
            return
        if not self.confirm:
            self.confirm = True
            self.message = "Click again to erase this world"
            return
        self.seed, self.edits, self.inv = random.randrange(10**9), {}, {}
        self.world = generate(self.seed)
        for cx in range(SIZE // CHUNK):
            for cz in range(SIZE // CHUNK):
                self.rebuild(cx, cz)
        top = np.nonzero(self.world[48, :, 48])[0][-1]
        self.pos, self.vy = np.array([48.5, top + 1.0, 48.5]), 0.0
        self.confirm, self.message = False, "New world created"

    def bind(self, code):
        self.binds[self.waiting] = code
        self.waiting = None
        self.ui_key = None
        self.save_settings()

    def left_handed(self):
        self.binds["break"], self.binds["place"] = self.binds["place"], self.binds["break"]

    def reset_controls(self):
        self.binds = {k: list(v) for k, v in DEFAULT_BINDS.items()}

    def save_settings(self):
        SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS.write_text(json.dumps({"binds": self.binds, "muted": self.muted}))

    def bind_name(self, name):
        kind, code = self.binds[name]
        if kind == "key":
            return pygame.key.name(code).title()
        return {1: "Left click", 2: "Middle click", 3: "Right click"}.get(code, f"Mouse {code}")

    def held(self, name):
        kind, code = self.binds[name]
        if kind == "key":
            return pygame.key.get_pressed()[code]
        index = {1: 0, 2: 1, 3: 2, 6: 3, 7: 4}.get(code)
        return index is not None and pygame.mouse.get_pressed(5)[index]

    def cube_vao(self, block):
        verts = []
        for _, shade, corners in FACES:
            for i in (0, 1, 2, 0, 2, 3):
                verts.extend([*corners[i], *(c * shade for c in COLORS[block]), block])
        vbo = self.ctx.buffer(np.array(verts, "f4").tobytes())
        return vbo, self.ctx.vertex_array(self.prog, [(vbo, "3f 3f 1f", "pos", "color", "mat")])

    def make_icons(self):
        """Draw every block with the world's own shader, so icons match the game."""
        cos, sin = math.cos, math.sin
        a, b = 0.6155, -math.pi / 4
        rx = np.array([[1, 0, 0], [0, cos(a), -sin(a)], [0, sin(a), cos(a)]])
        ry = np.array([[cos(b), 0, sin(b)], [0, 1, 0], [-sin(b), 0, cos(b)]])
        turn = rx @ ry
        m = np.identity(4)
        m[:3, :3] = np.diag([1.15, 1.15, -0.5]) @ turn
        m[:3, 3] = -m[:3, :3] @ (0.5, 0.5, 0.5)
        fbo = self.ctx.simple_framebuffer((96, 96), components=4)
        fbo.use()
        icons = {}
        for block in COLORS:
            fbo.clear(0, 0, 0, 0)
            self.ctx.enable(moderngl.DEPTH_TEST)
            self.prog["mvp"].write(m.T.astype("f4").tobytes())
            self.prog["eye"].value = tuple(turn.T @ (0, 0, 10) + 0.5)
            vbo, vao = self.cube_vao(block)
            vao.render()
            vao.release()
            vbo.release()
            img = pygame.image.frombuffer(fbo.read(components=4), (96, 96), "RGBA")
            icons[block] = pygame.transform.flip(img, False, True)
        fbo.release()
        self.ctx.screen.use()
        return icons

    def cube(self, surf, cx, cy, r, block):
        img = pygame.transform.smoothscale(self.icons[block], (2 * r + 4, 2 * r + 4))
        surf.blit(img, img.get_rect(center=(cx, cy)))

    def menu_items(self):
        back = ("Back", lambda: self.goto("pause"))
        if self.screen == "pause":
            return "Paused", [
                ("Resume", self.resume), ("Settings", lambda: self.goto("settings")),
                ("Sound: off" if self.muted else "Sound: on", self.mute),
                ("Save and quit", self.stop)]
        if self.screen == "settings":
            rules = self.rules
            return "Settings", [
                (f"Gamemode: {self.mode}", self.set_mode),
                (f"Flying: {'on' if rules['flying'] else 'off'}", lambda: self.flip("flying")),
                (f"Fast walking: {'on' if rules['fast'] else 'off'}", lambda: self.flip("fast")),
                (f"Low gravity: {'on' if rules['moon'] else 'off'}", lambda: self.flip("moon")),
                ("Controls", lambda: self.goto("controls")),
                ("New world", self.new_world), back]
        if self.screen == "controls":
            items = [(f"{label}: {'press...' if self.waiting == name else self.bind_name(name)}",
                      lambda n=name: setattr(self, "waiting", n))
                     for name, label in ACTIONS]
            return "Controls", items + [
                ("Swap for left hand", self.left_handed), ("Reset controls", self.reset_controls),
                ("Back", lambda: self.goto("settings"))]
        minutes = int(time.time() - self.started) // 60
        return f"{time.strftime('%H:%M')}   Session: {minutes} min", [
            ("Resume", self.resume), ("Screenshot", self.screenshot),
            ("Open OBS", self.obs), ("Save and quit", self.stop)]

    def draw_ui(self, w, h):
        mouse = pygame.mouse.get_pos() if self.screen else None
        key = (w, h, self.screen, tuple(self.hotbar), self.index, mouse, self.message,
               self.mode, tuple(self.inv.items()), int(time.time()) // 60)
        if key != self.ui_key:
            self.ui_key = key
            surf = pygame.Surface((w, h), pygame.SRCALPHA)
            self.buttons = []

            def text(font, value, center):
                img = font.render(value, True, (255, 255, 255))
                surf.blit(img, img.get_rect(center=center))

            def button(rect, action, label=""):
                hover = mouse and rect.collidepoint(mouse)
                pygame.draw.rect(surf, (95, 143, 78) if hover else (50, 61, 70), rect)
                text(self.font, label, rect.center)
                self.buttons.append((rect, action))

            def count(block, pos):
                if self.mode == "survival":
                    text(self.font, str(self.inv.get(str(block), 0)), pos)

            if self.screen is None:
                pygame.draw.rect(surf, (255, 255, 255), (w // 2 - 10, h // 2 - 1, 20, 3))
                pygame.draw.rect(surf, (255, 255, 255), (w // 2 - 1, h // 2 - 10, 3, 20))
                for i, block in enumerate(self.hotbar):
                    x = w // 2 + (i - 3) * 62
                    box = pygame.Rect(x - 29, h - 72, 58, 58)
                    pygame.draw.rect(surf, (20, 26, 32, 190), box)
                    if i == self.index:
                        pygame.draw.rect(surf, (255, 255, 255), box, 3)
                    self.cube(surf, x, h - 43, 22, block)
                    count(block, (x + 14, h - 27))
                text(self.font, NAMES[self.slot], (w // 2, h - 92))
            else:
                surf.fill((10, 14, 18, 185))
                if self.screen in ("build", "inventory"):
                    text(self.big, self.screen.title(), (w // 2, h // 2 - 190))
                    if self.screen == "inventory":
                        left = w // 2 - 420
                        pygame.draw.rect(surf, (35, 42, 50), (left, h // 2 - 150, 160, 340))
                        for n, color in enumerate(self.skin):
                            if color:
                                pygame.draw.rect(surf, pygame.Color(color), (
                                    left + 20 + n % 12 * 10, h // 2 - 130 + n // 12 * 10, 10, 10))
                        text(self.font, self.name, (left + 80, h // 2 + 140))
                    for n, block in enumerate(COLORS):
                        rect = pygame.Rect(0, 0, 100, 100)
                        rect.center = (w // 2 + (n % 4 - 1.5) * 112, h // 2 - 100 + n // 4 * 108)
                        button(rect, lambda b=block: self.pick(b))
                        self.cube(surf, rect.centerx, rect.centery - 10, 30, block)
                        count(block, (rect.right - 18, rect.top + 14))
                        text(self.font, NAMES[block], (rect.centerx, rect.bottom - 14))
                else:
                    title, items = self.menu_items()
                    text(self.big, title, (w // 2, h // 2 - 200))
                    columns = 2 if len(items) > 4 else 1
                    for i, (label, action) in enumerate(items):
                        rect = pygame.Rect(0, 0, 340, 44)
                        rect.center = (w // 2 + (i % columns - (columns - 1) / 2) * 352,
                                       h // 2 - 130 + i // columns * 54)
                        button(rect, action, label)
                    text(self.font, self.message, (w // 2, h // 2 + 270))
            if self.ui_tex:
                self.ui_tex.release()
            self.ui_tex = self.ctx.texture((w, h), 4, pygame.image.tobytes(surf, "RGBA", True))
        self.ui_tex.use()
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ov_vao.render(moderngl.TRIANGLE_STRIP, vertices=4)
        self.ctx.disable(moderngl.BLEND)

    def player_model(self, skin):
        """The 12x24 skin, one little box per pixel."""
        verts, px = [], 0.075
        for n, color in enumerate(skin):
            if not color:
                continue
            x, y = n % 12, n // 12
            r, g, b = rgb(color)
            origin = ((5 - x) * px, (23 - y) * px, -0.15)
            for _, shade, corners in FACES:
                for i in (0, 1, 2, 0, 2, 3):
                    verts.extend([origin[0] + corners[i][0] * px, origin[1] + corners[i][1] * px,
                                  origin[2] + corners[i][2] * 0.3,
                                  r * shade, g * shade, b * shade, 0])
        if not verts:
            return None
        vbo = self.ctx.buffer(np.array(verts, "f4").tobytes())
        return vbo, self.ctx.vertex_array(self.prog, [(vbo, "3f 3f 1f", "pos", "color", "mat")])

    def draw_players(self, viewproj, eye):
        for p in self.players.values():
            if not p["model"]:
                continue
            c, s = math.cos(-p["yaw"]), math.sin(-p["yaw"])
            m = np.array([[c, 0, s, p["pos"][0]], [0, 1, 0, p["pos"][1]],
                          [-s, 0, c, p["pos"][2]], [0, 0, 0, 1]])
            self.prog["mvp"].write((viewproj @ m).T.astype("f4").tobytes())
            self.prog["eye"].value = tuple((np.linalg.inv(m) @ (*eye, 1))[:3])
            p["model"][1].render()

    def add_player(self, pid, name, skin):
        self.players[pid] = {"name": name, "skin": skin, "model": self.player_model(skin),
                             "pos": [48.5, -10.0, 48.5], "yaw": 0.0}
        self.message = f"{name} joined"

    def broadcast(self, message, skip=None):
        for pid, peer in list(self.peers.items()):
            if pid != skip and (pid == 0 or pid in self.players):
                peer.send(message)

    def apply(self, cell, block):
        x, y, z = cell
        self.world[cell] = block
        self.edits[f"{x},{y},{z}"] = block
        for a, b in {((x + i) // CHUNK, (z + j) // CHUNK) for i in (-1, 0, 1) for j in (-1, 0, 1)}:
            if 0 <= a < SIZE // CHUNK and 0 <= b < SIZE // CHUNK:
                self.rebuild(a, b)

    def network(self):
        while not self.inbox.empty():
            pid, msg = self.inbox.get()
            if msg is None:
                if self.join:
                    self.peers.clear()
                    self.players.clear()
                    self.goto("pause")
                    self.message = "Disconnected from the host"
                else:
                    self.peers.pop(pid, None)
                    if self.players.pop(pid, None):
                        self.broadcast({"t": "leave", "id": pid})
                continue
            try:
                self.handle(pid, msg)
            except (KeyError, TypeError, ValueError, IndexError):
                if pid in self.peers:
                    self.peers[pid].close()
        if self.peers and time.time() - self.sent > 0.05:
            self.sent = time.time()
            self.broadcast({"t": "pos", "id": self.my_id, "pos": self.pos.tolist(),
                            "yaw": self.yaw})

    def handle(self, pid, msg):
        kind, host = msg["t"], not self.join
        who = pid if host else msg.get("id", 0)
        if host and kind == "hello" and pid in self.peers and pid not in self.players:
            if msg["version"] != VERSION:
                self.peers[pid].send({"t": "no", "reason": f"the host runs version {VERSION}"})
                return
            name, skin = str(msg["name"])[:16], clean_skin(msg["skin"])
            others = [[0, self.name, self.skin]] + [[i, p["name"], p["skin"]]
                                                    for i, p in self.players.items()]
            self.peers[pid].send({"t": "welcome", "id": pid, "seed": self.seed,
                                  "edits": self.edits, "mode": self.mode, "players": others})
            self.add_player(pid, name, skin)
            self.broadcast({"t": "join", "id": pid, "name": name, "skin": skin}, skip=pid)
        elif host and pid not in self.players:
            return
        elif kind == "join" and not host:
            self.add_player(who, str(msg["name"])[:16], clean_skin(msg["skin"]))
        elif kind == "leave" and not host:
            self.players.pop(who, None)
        elif kind == "pos" and who in self.players:
            pos, yaw = [float(v) for v in msg["pos"]], float(msg["yaw"])
            if len(pos) == 3 and all(map(math.isfinite, pos + [yaw])):
                self.players[who].update(pos=pos, yaw=yaw)
                if host:
                    self.broadcast({"t": "pos", "id": pid, "pos": pos, "yaw": yaw}, skip=pid)
        elif kind == "edit":
            x, y, z, block = (int(v) for v in msg["edit"])
            if (0 <= x < SIZE and 0 < y < HEIGHT and 0 <= z < SIZE
                    and (block == AIR or block in COLORS)):
                self.apply((x, y, z), block)
                if host:
                    self.broadcast({"t": "edit", "edit": [x, y, z, block]}, skip=pid)

    def draw_hand(self, proj):
        if self.hand_block != self.slot:
            self.hand_block = self.slot
            if self.hand:
                self.hand[1].release()
                self.hand[0].release()
            self.hand = self.cube_vao(self.slot)
        if not self.arm:
            verts = []
            for _, shade, corners in FACES:
                for i in (0, 1, 2, 0, 2, 3):
                    verts.extend([(corners[i][0] - 0.5) * 0.16, (corners[i][1] - 0.5) * 0.16,
                                  (corners[i][2] - 0.5) * 0.7,
                                  *(v * shade for v in rgb(self.skin[15 * 12 + 1] or "#dda880")), 0])
            vbo = self.ctx.buffer(np.array(verts, "f4").tobytes())
            self.arm = (vbo, self.ctx.vertex_array(self.prog, [(vbo, "3f 3f 1f", "pos", "color", "mat")]))
        jab = math.sin(math.pi * self.swing / 0.2)
        a, b = 0.25 - 0.6 * jab, 0.25
        rx = np.array([[1, 0, 0, 0], [0, math.cos(a), -math.sin(a), 0],
                       [0, math.sin(a), math.cos(a), 0], [0, 0, 0, 1]])
        ry = np.array([[math.cos(b), 0, math.sin(b), 0], [0, 1, 0, 0],
                       [-math.sin(b), 0, math.cos(b), 0], [0, 0, 0, 1]])
        model = ry @ rx
        model[:3, 3] = (0.46 - 0.1 * jab, -0.4 + 0.02 * math.sin(self.walk), -0.8)
        near = proj.copy()
        near[2] = 0.01 * proj[2] - 0.99 * proj[3]  # keep the hand in front of blocks
        held = np.identity(4)
        held[:3, :3] *= 0.2
        held[:3, 3] = (-0.1, -0.01, -0.5)
        for vao, m in ((self.arm[1], model), (self.hand[1], model @ held)):
            self.prog["mvp"].write((near @ m).T.astype("f4").tobytes())
            self.prog["eye"].value = tuple(np.linalg.inv(m)[:3, 3])
            vao.render()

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
        if self.join:
            return
        SAVE.parent.mkdir(parents=True, exist_ok=True)
        tmp = SAVE.with_suffix(".tmp")
        tmp.write_text(json.dumps({"seed": self.seed, "edits": self.edits,
                                   "pos": self.pos.tolist(), "mode": self.mode,
                                   "rules": self.rules, "inv": self.inv}))
        os.replace(tmp, SAVE)

    def run(self):
        clock = pygame.time.Clock()
        running = True
        while running:
            dt = min(clock.tick(60) / 1000, 0.05)
            for e in pygame.event.get():
                code = None
                if e.type == pygame.QUIT:
                    running = False
                elif e.type == pygame.WINDOWFOCUSLOST and not self.screen:
                    self.goto("pause")
                elif e.type == pygame.MOUSEWHEEL:
                    self.index = (self.index - e.y) % 7
                elif e.type == pygame.KEYDOWN:
                    if self.waiting:
                        if e.key == pygame.K_ESCAPE:
                            self.waiting, self.ui_key = None, None
                        else:
                            self.bind(["key", e.key])
                    elif (e.key == pygame.K_o and e.mod & pygame.KMOD_GUI) or e.key == pygame.K_F1:
                        self.open("overlay")
                    elif e.key == pygame.K_F11:
                        pygame.display.toggle_fullscreen()
                        self.grab(self.grabbed)
                    elif e.key == pygame.K_ESCAPE:
                        self.open(self.screen or "pause")
                    else:
                        code = ["key", e.key]
                        if pygame.K_1 <= e.key <= pygame.K_7:
                            self.index = e.key - pygame.K_1
                elif e.type == pygame.MOUSEBUTTONDOWN and e.button not in (4, 5):
                    if self.waiting:
                        self.bind(["mouse", e.button])
                    elif self.screen and e.button in (1, 3):
                        for rect, action in self.buttons:
                            if rect.collidepoint(e.pos):
                                self.sound()
                                action()
                                self.ui_key = None
                                self.save_settings()
                                break
                    else:
                        code = ["mouse", e.button]
                if code == self.binds["build"] and self.screen in (None, "build"):
                    self.open("build")
                elif code == self.binds["inventory"] and self.screen in (None, "inventory"):
                    self.open("inventory")
                elif code and not self.screen:
                    if code in (self.binds["break"], self.binds["place"]):
                        self.swing = 0.2
                        self.edit(code == self.binds["place"])
                    elif (code == self.binds["fly"] and self.mode == "creative"
                          and self.rules["flying"]):
                        self.flying, self.vy = not self.flying, 0.0

            self.swing = max(0.0, self.swing - dt)
            if self.grabbed:
                dx, dy = pygame.mouse.get_rel()
                self.yaw += dx * 0.0025
                self.pitch = max(-1.55, min(1.55, self.pitch - dy * 0.0025))
                fwd = self.held("forward") - self.held("back")
                side = self.held("right") - self.held("left")
                sprint, jump = self.held("sprint"), self.held("jump")
                base = 5 * (1.6 if self.rules["fast"] else 1) * (1.6 if sprint and not self.flying else 1)
                speed = base * (2 if self.flying else 1) * dt / (math.hypot(fwd, side) or 1)
                s, c = math.sin(self.yaw), math.cos(self.yaw)
                if (fwd or side) and self.ground:
                    self.walk += dt * 10
                self.move(0, (fwd * s + side * c) * speed)
                self.move(2, (-fwd * c + side * s) * speed)
                if self.flying:
                    self.vy = (jump - sprint) * 9.0
                else:
                    if jump and self.ground:
                        self.vy = 8.0
                    self.vy = max(self.vy - (10 if self.rules["moon"] else 24) * dt, -18)
                self.move(1, self.vy * dt)

            self.network()
            size = pygame.display.get_window_size()
            self.ctx.viewport = (0, 0, *size)
            self.draw(*size)
            if self.shot:
                self.save_screenshot(*size)
            self.draw_ui(*size)
            running = running and not self.quit
            pygame.display.set_caption(f"Stratum {VERSION}")
            pygame.display.flip()
        self.save()
        self.save_settings()
        pygame.quit()


if __name__ == "__main__":
    Game().run()
