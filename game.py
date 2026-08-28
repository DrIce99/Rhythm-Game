import pygame
import json
import random
import math
import os
import shutil
import tkinter as tk
from tkinter import filedialog
import numpy as np
import soundfile as sf
import librosa
import analyzer  # Il tuo analizzatore
import pygame.sndarray

# ─── COSTANTI ──────────────────────────────────────────────────────────────────

SCREEN_W, SCREEN_H = 800, 1200
HIT_ZONE_Y  = 690
VANISH_Y    = 90          # punto di fuga prospettico base
BASE_SPEED = 5.0
DROP_SPEED = 9.0
TRANSITION_SPEED = 0.05
FPS         = 60
AUDIO_LATENCY = 0.050

# Finestre di giudizio (secondi)
WIN_PERFECT = 0.033
WIN_GOOD    = 0.065
WIN_OK      = 0.090       # = TOLERANCE massima

# Posizioni corsie
SCREEN_CENTER_X = SCREEN_W // 2
LANE_OFFSET = 155

LANE_X = {
    "bass":   SCREEN_CENTER_X - LANE_OFFSET,
    "mid":    SCREEN_CENTER_X,
    "treble": SCREEN_CENTER_X + LANE_OFFSET,
    "both":   SCREEN_CENTER_X,
}
COLORS = {
    "bass":   (45, 160, 255),  # Blu
    "mid":    (200, 35, 255),  # Viola
    "treble": (255, 55, 55),   # Rosso
    "both":   (200, 35, 255),  # Viola
}
JUDGE_COLORS = {
    "PERFECT": (255, 220,  50),
    "GOOD":    (100, 255, 130),
    "OK":      (200, 200, 210),
    "MISS":    (255,  70,  70),
}

os.makedirs("audio", exist_ok=True)
os.makedirs("samples", exist_ok=True)
SCORE_FILE = "scores.json"

SETTINGS_FILE = "settings.json"

DEFAULT_SETTINGS = {
    "window_w": SCREEN_W,
    "window_h": SCREEN_H,
    "display_mode": "window",  # "window" | "fullscreen" | "borderless"
    "audio_latency": AUDIO_LATENCY,
}

VIGNETTE_SURFACE = None

# ─── SISTEMI DI EFFETTI E UTILITÀ ──────────────────────────────────────────────

class TimingMarker:
    __slots__ = ("offset", "life")

    def __init__(self, offset):
        self.offset = offset
        self.life = 1.0

    def update(self):
        self.life -= 0.025
        return self.life > 0

class Particle:
    __slots__ = ('x','y','vx','vy','life','decay','radius','color')
    def __init__(self, x, y, color, count_boost=1.0):
        angle = random.uniform(0, math.tau)
        spd   = random.uniform(2, 9) * count_boost
        self.x      = float(x)
        self.y      = float(y)
        self.vx     = math.cos(angle) * spd
        self.vy     = math.sin(angle) * spd - random.uniform(1, 4)
        self.life   = 1.0
        self.decay  = random.uniform(0.025, 0.055)
        self.radius = random.randint(2, 5)
        self.color  = color
    def update(self):
        self.x    += self.vx
        self.y    += self.vy
        self.vy   += 0.18  # gravità
        self.vx   *= 0.97
        self.life -= self.decay
        return self.life > 0
    def draw(self, surf):
        r, g, b = self.color
        fade = (min(255, r), min(255, g), min(255, b))
        pygame.draw.circle(surf, fade, (int(self.x), int(self.y)), max(1, self.radius))

class Shockwave:
    __slots__ = ('x','y','radius','life','color','thick')
    def __init__(self, x, y, color, thick=2):
        self.x      = x
        self.y      = y
        self.radius = 8.0
        self.life   = 1.0
        self.color  = color
        self.thick  = thick
    def update(self):
        self.radius += 14
        self.life   -= 0.065
        return self.life > 0
    def draw(self, surf):
        r, g, b = self.color
        fade = (int(r * self.life), int(g * self.life), int(b * self.life))
        pygame.draw.circle(surf, fade, (int(self.x), int(self.y)), int(self.radius),
                           max(1, int(self.life * self.thick)))

class JudgmentText:
    __slots__ = ('text','x','y','life','color')
    def __init__(self, text, x, y):
        self.text  = text
        self.x     = float(x)
        self.y     = float(y)
        self.life  = 255
        self.color = JUDGE_COLORS.get(text, (255, 255, 255))
    def update(self):
        self.y     -= 1.2
        self.life  -= 7
        return self.life > 0
    def draw(self, surf, font):
        text_surf = font.render(self.text, True, self.color)
        alpha_surf = pygame.Surface(text_surf.get_size(), pygame.SRCALPHA)
        alpha_surf.fill((255, 255, 255, self.life), special_flags=pygame.BLEND_RGBA_MULT)
        alpha_surf.blit(text_surf, (0, 0), special_flags=pygame.BLEND_RGBA_ADD)
        surf.blit(alpha_surf, (int(self.x - text_surf.get_width() // 2), int(self.y)))

class DropRing:
    __slots__ = ('x','y','radius','life')
    def __init__(self, x, y):
        self.x      = x
        self.y      = y
        self.radius = 20.0
        self.life   = 1.0
    def update(self):
        self.radius += 22
        self.life   -= 0.04
        return self.life > 0
    def draw(self, surf):
        alpha = self.life
        r, g, b = int(255 * alpha), int(80 * alpha), int(200 * alpha)
        pygame.draw.circle(surf, (r, g, b), (int(self.x), int(self.y)),
                           int(self.radius), max(1, int(alpha * 4)))

def lerp(a, b, t): return a + (b - a) * t
def lerp_color(c1, c2, t): return tuple(int(lerp(a, b, t)) for a, b in zip(c1, c2))

# ─── FUNZIONI DI DISEGNO PROSPETTICO ───────────────────────────────────────────

def draw_background(surf, drop_i, beat_flash, dyn_vanish_y):
    base = (8, 4, 16)
    drop_tint = (30, 4, 14)
    bg = lerp_color(base, drop_tint, drop_i)
    bf = int(beat_flash * 18)
    bg = tuple(min(255, max(0, c + bf)) for c in bg)
    surf.fill(bg)
    steps = 8
    for s in range(steps):
        prog = s / steps
        y_line = int(dyn_vanish_y + (HIT_ZONE_Y - dyn_vanish_y) * prog)
        brightness = int(15 + prog * 30 + drop_i * 20)
        pygame.draw.line(surf, (brightness, brightness // 2, brightness + 5),
                         (0, y_line), (SCREEN_W, y_line), 1)

def draw_perspective(surf, drop_i, dyn_vanish_y, bass_energy):
    t = drop_i
    col = lerp_color((40, 40, 65), (90, 20, 70), t)
    
    # La strada si allarga o si stringe con i bassi
    base_w = 260
    road_w = base_w + (bass_energy * 100 * drop_i) 
    
    cx = SCREEN_W // 2
    pygame.draw.line(surf, col, (cx, dyn_vanish_y), (cx - road_w, HIT_ZONE_Y), 2)
    pygame.draw.line(surf, col, (cx, dyn_vanish_y), (cx + road_w, HIT_ZONE_Y), 2)
    
    hz_col = lerp_color((90, 90, 120), (220, 60, 180), t)
    pygame.draw.line(surf, hz_col, (20, HIT_ZONE_Y), (SCREEN_W - 20, HIT_ZONE_Y), 2)

def draw_fourier_tunnel(surf, bars, drop_i, dyn_vanish_y, bass_energy):
    """Renderizza l'FFT in un tunnel prospettico tridimensionale"""
    bands = len(bars)
    if bands == 0: return
    
    cx = SCREEN_W // 2
    
    for i in range(bands):
        val = bars[i]
        if val < 0.02: continue
        
        # Basse frequenze in fondo (vicino a vanish), Alte in primo piano
        lane_prog = i / (bands - 1)
        depth = 1.0 - lane_prog 
        
        y = lerp(HIT_ZONE_Y, dyn_vanish_y, depth)
        
        # Prospettiva per la larghezza a quella specifica "Y"
        prog_y = (y - dyn_vanish_y) / (HIT_ZONE_Y - dyn_vanish_y)
        current_width = 260 * prog_y
        
        # La barra cresce con l'intensità e la prospettiva
        bar_h = val * 180 * (0.3 + prog_y) 
        
        # Gradiente colore base
        color = lerp_color((45, 160, 255), (255, 55, 55), lane_prog)
        
        if drop_i > 0:
            drop_color = lerp_color((200, 35, 255), (255, 255, 255), val)
            color = lerp_color(color, drop_color, drop_i)
        
        # Quad a sinistra
        x_l = cx - current_width - 15 - (val * 40 * drop_i)
        w_quad = max(4, 20 * prog_y)
        rect_l = [(x_l, y), (x_l - w_quad, y), (x_l - w_quad, y - bar_h), (x_l, y - bar_h)]
        pygame.draw.polygon(surf, color, rect_l)
        
        # Quad a destra
        x_r = cx + current_width + 15 + (val * 40 * drop_i)
        rect_r = [(x_r, y), (x_r + w_quad, y), (x_r + w_quad, y - bar_h), (x_r, y - bar_h)]
        pygame.draw.polygon(surf, color, rect_r)

def draw_helpers(surf, hits, current_time, font_small, key_state=None, key_flash=None):
    if key_state is None:
        key_state = {}

    if key_flash is None:
        key_flash = {}

    KEY_LABELS = {
        "bass": "F",
        "treble": "J",
        "mid": "SPACE",
        "both": "F / J",
    }

    f_active = bool(key_state.get("f", False)) or key_flash.get("f", 0.0) > 0.0
    space_active = bool(key_state.get("space", False)) or key_flash.get("space", 0.0) > 0.0
    j_active = bool(key_state.get("j", False)) or key_flash.get("j", 0.0) > 0.0

    f_flash = key_flash.get("f", 0.0)
    space_flash = key_flash.get("space", 0.0)
    j_flash = key_flash.get("j", 0.0)

    for hit_type, hx in LANE_X.items():
        ht = hit_type.strip()

        base_color = COLORS.get(hit_type, COLORS.get(ht, (255, 255, 255)))
        label = KEY_LABELS.get(ht, "")

        nearest_ttf = None

        for h in hits:
            if h['type'] == ht:
                ttf = h['time'] - current_time
                if 0.0 < ttf < 0.7:
                    nearest_ttf = ttf
                    break

        if nearest_ttf is not None:
            proximity = 1.0 - (nearest_ttf / 0.7)
            radius = int(32 + proximity * 12)
            thickness = int(2 + proximity * 3)
            bright = tuple(
                min(255, int(c * (0.55 + 0.45 * proximity)))
                for c in base_color
            )
        else:
            radius, thickness = 30, 2
            bright = tuple(max(20, c // 3) for c in base_color)

        active = False
        flash = 0.0

        if ht == "bass":
            # F illumina bass.
            # SPACE illumina anche bass perché nel tuo codice SPACE funziona come tasto blu/bass.
            active = f_active or space_active
            flash = max(f_flash, space_flash)

        elif ht == "mid":
            active = space_active
            flash = space_flash

        elif ht == "treble":
            active = j_active
            flash = j_flash

        elif ht == "both":
            active = f_active or space_active or j_active
            flash = max(f_flash, space_flash, j_flash)

        if active:
            flash = max(0.0, min(1.0, flash))

            radius = max(radius, int(34 + flash * 10))
            thickness = max(thickness, 4)

            bright = tuple(
                min(255, int(c * (0.85 + 0.15 * flash)))
                for c in base_color
            )

            fill_alpha = int(70 + 100 * flash)
            glow_alpha = int(35 + 55 * flash)

            # Cerchio pieno luminoso
            pygame.draw.circle(
                surf,
                (*base_color, fill_alpha),
                (hx, HIT_ZONE_Y),
                radius,
            )

            # Glow esterno
            pygame.draw.circle(
                surf,
                (*base_color, glow_alpha),
                (hx, HIT_ZONE_Y),
                radius + 10 + int(8 * flash),
                5,
            )

        pygame.draw.circle(surf, bright, (hx, HIT_ZONE_Y), radius, thickness)
        pygame.draw.circle(surf, tuple(c // 2 for c in bright), (hx, HIT_ZONE_Y), 4)

        if label:
            lbl = font_small.render(label, True, bright)
            surf.blit(
                lbl,
                (hx - lbl.get_width() // 2, HIT_ZONE_Y + radius + 5),
            )

def draw_notes(surf, hits, current_time, current_speed, dyn_vanish_y):
    cx = SCREEN_W // 2

    for h in hits:
        ttf = h['time'] - current_time
        prog = 1.0 - (ttf * current_speed / 7.0)

        if not (0.0 <= prog <= 1.12):
            continue

        target_x = LANE_X[h['type']]
        x_pos = int(cx + (target_x - cx) * prog)
        y_pos = int(dyn_vanish_y + (HIT_ZONE_Y - dyn_vanish_y) * prog)

        color = COLORS[h['type']]
        size = int(5 + prog * 34)

        # Trail leggero
        for k in range(3, 0, -1):
            t2 = ttf + k * 0.035
            p2 = 1.0 - (t2 * current_speed / 7.0)

            if 0.0 <= p2 <= 1.12:
                tx = int(cx + (target_x - cx) * p2)
                ty = int(dyn_vanish_y + (HIT_ZONE_Y - dyn_vanish_y) * p2)
                ts = max(2, int(size * (1.0 - k * 0.22)))

                fade = tuple(max(0, min(255, c // (k + 2))) for c in color)
                pygame.draw.circle(surf, fade, (tx, ty), ts)

        # Glow
        if size > 6:
            glow_size = size * 4
            glow = pygame.Surface((glow_size, glow_size), pygame.SRCALPHA)
            pygame.draw.circle(glow, (*color, 42), (glow_size // 2, glow_size // 2), glow_size // 2)
            surf.blit(glow, (x_pos - glow_size // 2, y_pos - glow_size // 2))

        # Nota principale
        pygame.draw.circle(surf, color, (x_pos, y_pos), max(2, size))
        pygame.draw.circle(surf, (255, 255, 255), (x_pos, y_pos), max(2, size), 2)

        # Highlight
        if size > 12:
            hi = max(1, size // 4)
            pygame.draw.circle(surf, (245, 245, 255), (x_pos - hi, y_pos - hi), hi)

def draw_timing_bar(surf, markers, font_small):
    bar_w, bar_h = 520, 16
    x = SCREEN_W // 2 - bar_w // 2
    y = HIT_ZONE_Y + 105

    bg = pygame.Surface((bar_w + 14, bar_h + 14), pygame.SRCALPHA)
    pygame.draw.rect(bg, (8, 10, 20, 215), (0, 0, bar_w + 14, bar_h + 14), border_radius=12)
    surf.blit(bg, (x - 7, y - 7))

    def zone_w(win):
        return int(bar_w * clamp(win / WIN_OK, 0.0, 1.0))

    zones = [
        (WIN_OK, (55, 60, 82)),
        (WIN_GOOD, (40, 105, 78)),
        (WIN_PERFECT, (165, 150, 45)),
    ]

    for win, col in zones:
        w = zone_w(win)
        rect = pygame.Rect(SCREEN_W // 2 - w // 2, y, w, bar_h)
        pygame.draw.rect(surf, col, rect, border_radius=7)

    pygame.draw.line(
        surf,
        (245, 245, 255),
        (SCREEN_W // 2, y - 5),
        (SCREEN_W // 2, y + bar_h + 5),
        2,
    )

    early_txt = font_small.render("PRESTO", True, (100, 180, 255))
    late_txt = font_small.render("TARDI", True, (255, 120, 100))

    surf.blit(early_txt, (x - early_txt.get_width() - 10, y))
    surf.blit(late_txt, (x + bar_w + 10, y))

    for m in markers:
        off = clamp(m.offset, -WIN_OK, WIN_OK)
        px = SCREEN_W // 2 + int((off / WIN_OK) * (bar_w // 2 - 10))
        py = y + bar_h // 2

        if abs(m.offset) <= WIN_PERFECT:
            col = (255, 220, 50)
        elif m.offset < 0:
            col = (90, 180, 255)
        else:
            col = (255, 110, 90)

        fade_col = tuple(int(c * m.life) for c in col)

        pygame.draw.circle(surf, fade_col, (px, py), 8)
        pygame.draw.circle(surf, (255, 255, 255), (px, py), 8, 1)

def get_vignette():
    global VIGNETTE_SURFACE

    if VIGNETTE_SURFACE is None:
        VIGNETTE_SURFACE = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)

        for i in range(70):
            t = i / 70
            alpha = int(105 * (1.0 - t) ** 2)
            pad = i * 6

            pygame.draw.rect(
                VIGNETTE_SURFACE,
                (0, 0, 0, alpha),
                (pad, pad, SCREEN_W - pad * 2, SCREEN_H - pad * 2),
                width=18,
                border_radius=26,
            )

    return VIGNETTE_SURFACE

def draw_lane_aura(surf, drop_i, current_time):
    aura = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
    cx = SCREEN_W // 2

    for i, (hit_type, hx) in enumerate(LANE_X.items()):
        col = COLORS[hit_type]
        pulse = 0.5 + 0.5 * math.sin(current_time * 3.0 + i * 1.7)
        alpha = int(16 + drop_i * 38 + pulse * 12)

        pygame.draw.line(
            aura,
            (*col, alpha),
            (hx, HIT_ZONE_Y),
            (cx, VANISH_Y),
            16,
        )

    surf.blit(aura, (0, 0))

def draw_drop_edge_glow(surf, drop_i):
    if drop_i <= 0.02:
        return

    edge = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
    alpha = int(65 * drop_i)

    pygame.draw.rect(edge, (255, 0, 180, alpha), (0, 0, SCREEN_W, 12))
    pygame.draw.rect(edge, (255, 0, 180, alpha), (0, SCREEN_H - 12, SCREEN_W, 12))
    pygame.draw.rect(edge, (90, 0, 255, alpha), (0, 0, 12, SCREEN_H))
    pygame.draw.rect(edge, (90, 0, 255, alpha), (SCREEN_W - 12, 0, 12, SCREEN_H))

    surf.blit(edge, (0, 0))

# ─── SISTEMA DI SALVATAGGIO PUNTEGGI ───────────────────────────────────────────

def load_scores():
    if not os.path.exists(SCORE_FILE): return {}
    with open(SCORE_FILE, "r") as f:
        try: return json.load(f)
        except: return {}

def save_score(level_name, score):
    scores = load_scores()
    if level_name not in scores: scores[level_name] = []
    scores[level_name].append(score)
    scores[level_name].sort(reverse=True)
    return scores[level_name].index(score) + 1 

def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def load_settings():
    if not os.path.exists(SETTINGS_FILE):
        return dict(DEFAULT_SETTINGS)

    try:
        with open(SETTINGS_FILE, "r") as f:
            data = json.load(f)
        out = dict(DEFAULT_SETTINGS)
        out.update(data)
        return out
    except Exception:
        return dict(DEFAULT_SETTINGS)


def save_settings(settings):
    with open(SETTINGS_FILE, "w") as f:
        json.dump(settings, f, indent=4)


def apply_display(settings):
    mode = settings.get("display_mode", "window")
    w = int(settings.get("window_w", SCREEN_W))
    h = int(settings.get("window_h", SCREEN_H))

    flags = 0

    if mode == "fullscreen":
        flags |= pygame.FULLSCREEN
    elif mode == "borderless":
        info = pygame.display.Info()
        w, h = info.current_w, info.current_h
        flags |= pygame.NOFRAME

    return pygame.display.set_mode((w, h), flags)


def get_ui_mouse(screen):
    """
    Converte la posizione del mouse reale in coordinate virtuali 800x1200.
    Questo permette di cambiare dimensione finestra senza riscrivere tutta la UI.
    """
    mx, my = pygame.mouse.get_pos()
    sw, sh = screen.get_size()
    cw, ch = SCREEN_W, SCREEN_H

    if sw <= 0 or sh <= 0:
        return 0, 0

    scale = min(sw / cw, sh / ch)
    if scale <= 0:
        return 0, 0

    nw, nh = int(cw * scale), int(ch * scale)
    ox, oy = (sw - nw) // 2, (sh - nh) // 2

    x = (mx - ox) / scale
    y = (my - oy) / scale

    return int(clamp(x, 0, cw - 1)), int(clamp(y, 0, ch - 1))

def present(screen, canvas):
    """
    Disegna il canvas virtuale 800x1200 dentro la finestra reale,
    mantenendo le proporzioni.
    """
    sw, sh = screen.get_size()
    cw, ch = canvas.get_size()

    scale = min(sw / cw, sh / ch)
    if scale <= 0:
        return

    nw, nh = int(cw * scale), int(ch * scale)

    if (nw, nh) == (cw, ch):
        out = canvas
    else:
        out = pygame.transform.smoothscale(canvas, (nw, nh))

    screen.fill((0, 0, 0))
    screen.blit(out, ((sw - nw) // 2, (sh - nh) // 2))
    pygame.display.flip()

def make_click_sound(freq=1300, dur=0.035, volume=0.4):
    init = pygame.mixer.get_init()
    if not init:
        return None

    sr, _, channels = init
    n = int(sr * dur)

    t = np.linspace(0, dur, n, False)
    env = np.exp(-t * 70)
    mono = (np.sin(2 * np.pi * freq * t) * env * 32767 * volume).astype(np.int16)

    if channels == 1:
        arr = mono
    else:
        arr = np.stack([mono] * channels, axis=1)

    return pygame.sndarray.make_sound(np.ascontiguousarray(arr))


def run_audio_calibration(canvas, screen, clock, settings):
    """
    Calibrazione guidata:
    - suona dei click a intervalli regolari
    - il giocatore preme F/SPACE quando sente il click
    - viene calcolato l'offset medio
    """
    font = pygame.font.SysFont("Arial", 30, bold=True)
    font_small = pygame.font.SysFont("Arial", 18, bold=True)

    click = make_click_sound()
    interval = 0.55

    now0 = pygame.time.get_ticks() / 1000.0
    next_beat = now0 + 1.0
    last_beat = None

    offsets = []
    flash = 0.0

    while True:
        clock.tick(FPS)
        now = pygame.time.get_ticks() / 1000.0

        if now >= next_beat:
            last_beat = next_beat
            next_beat += interval
            flash = 1.0
            if click:
                click.play()

        flash = max(0.0, flash - 0.06)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit()

            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return None

            if event.type == pygame.KEYDOWN and event.key == pygame.K_RETURN and offsets:
                return sum(offsets) / len(offsets)

            if event.type == pygame.KEYDOWN and event.key in (pygame.K_f, pygame.K_SPACE):
                if last_beat is not None:
                    off = now - last_beat
                    if -0.25 <= off <= 0.25:
                        offsets.append(off)

        canvas.fill((8, 5, 16))

        pulse_r = int(80 + flash * 70)
        pulse_col = (
            int(80 + flash * 175),
            int(60 + flash * 160),
            int(120 + flash * 100),
        )
        pygame.draw.circle(canvas, pulse_col, (SCREEN_W // 2, 430), pulse_r)

        avg = sum(offsets) / len(offsets) if offsets else 0.0

        title = font.render("Calibrazione audio", True, (240, 240, 255))
        canvas.blit(title, (SCREEN_W // 2 - title.get_width() // 2, 150))

        info1 = font_small.render(
            "Premi F o SPACE quando senti il click.",
            True,
            (190, 190, 210),
        )
        info2 = font_small.render(
            "ENTER applica. ESC annulla.",
            True,
            (190, 190, 210),
        )
        canvas.blit(info1, (SCREEN_W // 2 - info1.get_width() // 2, 620))
        canvas.blit(info2, (SCREEN_W // 2 - info2.get_width() // 2, 650))

        txt = font.render(f"Offset medio: {avg * 1000:.0f} ms", True, (255, 220, 80))
        canvas.blit(txt, (SCREEN_W // 2 - txt.get_width() // 2, 720))

        sample_txt = font_small.render(f"Campioni: {len(offsets)} / 12", True, (150, 150, 170))
        canvas.blit(sample_txt, (SCREEN_W // 2 - sample_txt.get_width() // 2, 760))

        present(screen, canvas)

        if len(offsets) >= 12:
            return avg

# ─── FUNZIONI DI MENU ──────────────────────────────────────────────────────────

def open_file_dialog():
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    filepath = filedialog.askopenfilename(
        title="Seleziona un file Audio",
        filetypes=[("Audio Files", "*.mp3 *.wav")]
    )
    root.destroy()
    return filepath

def get_available_levels():
    levels = []
    for file in os.listdir("samples"):
        if file.endswith(".json"):
            name = file[:-5]
            if os.path.exists(f"audio/{name}.mp3"):
                levels.append((name, f"audio/{name}.mp3", f"samples/{file}"))
            elif os.path.exists(f"audio/{name}.wav"):
                levels.append((name, f"audio/{name}.wav", f"samples/{file}"))
    return levels

# ─── GIOCO PRINCIPALE ──────────────────────────────────────────────────────────

def run_game(canvas, screen, clock, audio_file, map_file, settings):
    font       = pygame.font.SysFont("Arial", 22, bold=True)
    font_big   = pygame.font.SysFont("Arial", 44, bold=True)
    font_med   = pygame.font.SysFont("Arial", 30, bold=True)
    font_small = pygame.font.SysFont("Arial", 15, bold=True)
    font_judge = pygame.font.SysFont("Arial", 30, bold=True)
    latency = float(settings.get("audio_latency", AUDIO_LATENCY))
    music_time_offset = 0.0
    acc_num = 0.0
    acc_den = 0.0

    with open(map_file, 'r') as f:
        raw = json.load(f)
    if isinstance(raw, list):
        hits_src, drops = raw, []
    else:
        hits_src = raw.get('hits', [])
        drops    = raw.get('drops', [])

    hits = [dict(h) for h in hits_src]
    total_notes = len(hits)

    def in_drop(t): return any(d['start'] <= t <= d['end'] for d in drops)

    particles, shockwaves, judgments, drop_rings = [], [], [], []
    timing_markers = []
    score, combo, max_combo, hit_count, miss_count = 0, 0, 0, 0, 0
    drop_intensity, beat_flash = 0.0, 0.0
    shake_x = shake_y = 0
    was_in_drop = False

    current_speed = BASE_SPEED
    global_alpha = 0
    key_state = {
        "f": False,
        "space": False,
        "j": False,
    }

    key_flash = {
        "f": 0.0,
        "space": 0.0,
        "j": 0.0,
    }

    # PIPELINE AUDIO FFT
    window_size = 2048
    bands = 32
    spectrum_bars = np.zeros(bands)
    display_bars = np.zeros(bands)
    fft_fps_timer = 0
    bass_energy = 0.0

    paused = False
    resume_media = 0.0
    last_frame = None
    
    try:
        audio_data, sr = sf.read(audio_file)
        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=1) # Mono mix
    except Exception as e:
        print(f"Errore lettura raw audio per FFT: {e}")
        audio_data, sr = None, 44100

    pygame.mixer.music.load(audio_file)
    pygame.mixer.music.play()

    running = True
    while running:
        clock.tick(FPS)

        if paused:
            pygame.mouse.set_visible(True)

            mx, my = get_ui_mouse(screen)
            click = False
            resume_requested = False

            bw, bh = 320, 64
            rect_resume = pygame.Rect(SCREEN_W // 2 - bw // 2, 460, bw, bh)
            rect_restart = pygame.Rect(SCREEN_W // 2 - bw // 2, 550, bw, bh)
            rect_quit = pygame.Rect(SCREEN_W // 2 - bw // 2, 640, bw, bh)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    exit()

                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    resume_requested = True

                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    click = True

            if click:
                if rect_resume.collidepoint(mx, my):
                    resume_requested = True

                if rect_restart.collidepoint(mx, my):
                    pygame.mixer.music.stop()
                    return "RESTART"

                if rect_quit.collidepoint(mx, my):
                    pygame.mixer.music.stop()
                    return None

            if resume_requested:
                paused = False
                pygame.mouse.set_visible(False)
                pygame.mixer.music.play(start=resume_media)
                music_time_offset = resume_media
                continue

            if last_frame is not None:
                canvas.blit(last_frame, (0, 0))
            else:
                canvas.fill((0, 0, 0))

            overlay = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 175))
            canvas.blit(overlay, (0, 0))

            pause_title = font_big.render("PAUSA", True, (240, 240, 255))
            canvas.blit(pause_title, (SCREEN_W // 2 - pause_title.get_width() // 2, 280))

            pygame.draw.rect(
                canvas,
                (50, 170, 100) if rect_resume.collidepoint(mx, my) else (30, 110, 70),
                rect_resume,
                border_radius=12,
            )

            pygame.draw.rect(
                canvas,
                (180, 130, 50) if rect_restart.collidepoint(mx, my) else (120, 85, 35),
                rect_restart,
                border_radius=12,
            )

            pygame.draw.rect(
                canvas,
                (170, 60, 90) if rect_quit.collidepoint(mx, my) else (110, 40, 60),
                rect_quit,
                border_radius=12,
            )

            txt_resume = font_med.render("Riprendi", True, (255, 255, 255))
            txt_restart = font_med.render("Ricomincia", True, (255, 255, 255))
            txt_quit = font_med.render("Torna ai livelli", True, (255, 255, 255))

            canvas.blit(txt_resume, (rect_resume.centerx - txt_resume.get_width() // 2, rect_resume.centery - txt_resume.get_height() // 2))
            canvas.blit(txt_restart, (rect_restart.centerx - txt_restart.get_width() // 2, rect_restart.centery - txt_restart.get_height() // 2))
            canvas.blit(txt_quit, (rect_quit.centerx - txt_quit.get_width() // 2, rect_quit.centery - txt_quit.get_height() // 2))

            present(screen, canvas)
            continue
        
        raw_pos = pygame.mixer.music.get_pos()
        if raw_pos == -1:
            running = False
            continue
            
        current_time = (raw_pos / 1000.0) + music_time_offset - latency
        if current_time < 0: continue

        cur_drop = in_drop(current_time)

        if cur_drop:
            target_speed = DROP_SPEED
        else:
            target_speed = BASE_SPEED

        current_speed += (target_speed - current_speed) * TRANSITION_SPEED

        target_di = 1.0 if cur_drop else 0.0
        drop_intensity += (target_di - drop_intensity) * TRANSITION_SPEED

        if cur_drop and not was_in_drop:
            beat_flash = 1.0
            for _ in range(4): drop_rings.append(DropRing(SCREEN_W // 2, SCREEN_H // 2))
        was_in_drop = cur_drop

        beat_flash = max(0.0, beat_flash - 0.04)
        shake_x    = max(0, shake_x - 1)
        shake_y    = max(0, shake_y - 1)

        # ─── REALTIME MEL SPECTROGRAM ───
        fft_fps_timer += 1
        if audio_data is not None and fft_fps_timer >= 2: # 30 FPS Check
            fft_fps_timer = 0
            sample_pos = int(max(0, current_time) * sr)
            if sample_pos + window_size < len(audio_data):
                chunk = audio_data[sample_pos : sample_pos + window_size]
                try:
                    # Mel Spectrogram
                    mel = librosa.feature.melspectrogram(y=chunk, sr=sr, n_fft=window_size, hop_length=window_size+1, n_mels=bands)
                    mel = np.squeeze(mel)
                    
                    # Logarithmic scaling 
                    mel = np.log1p(mel * 15) 
                    
                    # Normalize
                    m_max = np.max(mel)
                    if m_max > 0.01:
                        mel = mel / m_max
                        
                    spectrum_bars = mel
                except:
                    pass

        # Lerp visivo delle barre
        for i in range(bands):
            display_bars[i] += (spectrum_bars[i] - display_bars[i]) * 0.25
        
        bass_energy = np.mean(display_bars[:3]) if bands > 0 else 0.0
        
        # Deformazione del mondo basata sui bassi
        dynamic_vanish_y = VANISH_Y + (bass_energy * 50 * drop_intensity)

        # ─── GESTIONE EVENTI INPUT ───
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); exit()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                resume_media = max(0.0, current_time + latency)
                pygame.mixer.music.stop()
                paused = True

            key_blue_pressed = False
            key_red_pressed  = False

            if event.type == pygame.KEYDOWN:
                if not getattr(event, "repeat", 0):
                    if event.key == pygame.K_f:
                        key_state["f"] = True
                        key_flash["f"] = 1.0

                    if event.key == pygame.K_SPACE:
                        key_state["space"] = True
                        key_flash["space"] = 1.0

                    if event.key == pygame.K_j:
                        key_state["j"] = True
                        key_flash["j"] = 1.0

                    if event.key in (pygame.K_f, pygame.K_SPACE):
                        key_blue_pressed = True

                    if event.key == pygame.K_j:
                        key_red_pressed = True

            if event.type == pygame.KEYUP:
                if event.key == pygame.K_f:
                    key_state["f"] = False

                if event.key == pygame.K_SPACE:
                    key_state["space"] = False

                if event.key == pygame.K_j:
                    key_state["j"] = False

            if event.type == pygame.MOUSEBUTTONDOWN:
                if event.button in (1, 3):
                    key_red_pressed = True
                    key_flash["j"] = max(key_flash["j"], 1.0)
            
            if event.type == pygame.MOUSEBUTTONDOWN:
                if event.button in (1, 3): key_red_pressed = True

            if key_blue_pressed or key_red_pressed:
                best_h = None
                hits_in_window = [h for h in hits if abs(h['time'] - current_time) <= WIN_OK]
                hits_in_window.sort(key=lambda x: x['time']) 

                for h in hits_in_window:
                    is_correct_key = (
                        (h['type'] == 'bass'   and key_blue_pressed) or
                        (h['type'] == 'treble' and key_red_pressed) or
                        (h['type'] == 'both'   and (key_blue_pressed or key_red_pressed))
                    )
                    if is_correct_key:
                        best_h = h
                        break 

                if best_h:
                    diff = abs(best_h['time'] - current_time)
                    if diff <= WIN_PERFECT: jtext, pts = "PERFECT", 300
                    elif diff <= WIN_GOOD:  jtext, pts = "GOOD", 150
                    else:                   jtext, pts = "OK", 50

                    signed_offset = current_time - best_h['time']
                    timing_markers.append(TimingMarker(signed_offset))

                    if len(timing_markers) > 18:
                        timing_markers.pop(0)

                    acc_den += 1.0
                    if jtext == "PERFECT":
                        acc_num += 1.0
                    elif jtext == "GOOD":
                        acc_num += 0.75
                    else:
                        acc_num += 0.40

                    score += pts * (1 + combo // 10)
                    combo += 1
                    max_combo = max(max_combo, combo)
                    hit_count += 1
                    
                    hx, col = LANE_X[best_h['type']], COLORS[best_h['type']]
                    boost = 1.4 if cur_drop else 1.0
                    for _ in range(int(15 * boost)): 
                        particles.append(Particle(hx, HIT_ZONE_Y, col, boost))
                    
                    shockwaves.append(Shockwave(hx, HIT_ZONE_Y, col, thick=3))
                    judgments.append(JudgmentText(jtext, hx, HIT_ZONE_Y - 50))
                    
                    shake_x, shake_y = (12 if cur_drop else 5), (10 if cur_drop else 4)
                    hits.remove(best_h)
        for k in key_flash:
            key_flash[k] = max(0.0, key_flash[k] - 0.10)

        particles  = [p for p in particles  if p.update()]
        shockwaves = [s for s in shockwaves if s.update()]
        judgments  = [j for j in judgments  if j.update()]
        drop_rings = [d for d in drop_rings if d.update()]
        timing_markers = [m for m in timing_markers if m.update()]

        for h in hits[:]:
            if h['time'] - current_time < -WIN_OK:
                hits.remove(h)
                combo = 0
                miss_count += 1
                acc_den += 1.0
                judgments.append(JudgmentText("MISS", LANE_X[h['type']], HIT_ZONE_Y - 50))

        if global_alpha < 255: global_alpha = min(255, global_alpha + 5)

        # ─── DISEGNO CON ALPHA E DEFORMAZIONE ───
        game_surf = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        
        draw_background(game_surf, drop_intensity, beat_flash, dynamic_vanish_y)
        draw_perspective(game_surf, drop_intensity, dynamic_vanish_y, bass_energy)
        draw_fourier_tunnel(game_surf, display_bars, drop_intensity, dynamic_vanish_y, bass_energy)
        draw_lane_aura(game_surf, drop_intensity, current_time)
        
        for dr in drop_rings: dr.draw(game_surf)
        draw_notes(game_surf, hits, current_time, current_speed, dynamic_vanish_y)
        draw_helpers(game_surf, hits, current_time, font_small, key_state, key_flash)
        
        for sw in shockwaves: sw.draw(game_surf)
        for p in particles: p.draw(game_surf)
        for j in judgments: j.draw(game_surf, font_judge)
        draw_timing_bar(game_surf, timing_markers, font_small)
        draw_drop_edge_glow(game_surf, drop_intensity)

        game_surf.blit(get_vignette(), (0, 0))

        # HUD
        game_surf.blit(font.render(f"SCORE  {score:,}", True, (230, 230, 255)), (16, 16))
        cc = (255, 210, 30) if combo >= 20 else (120, 255, 130) if combo >= 10 else (160, 160, 190)
        game_surf.blit(font.render(f"COMBO  {combo}×", True, cc), (16, 44))
        judged_count = hit_count + miss_count

        if total_notes == 0:
            acc_pct = 0
        elif acc_den <= 0:
            acc_pct = 100
        else:
            acc_pct = int(round((acc_num / acc_den) * 100))

        acc_s = font_small.render(f"{acc_pct}%  acc", True, (100, 100, 130))
        game_surf.blit(acc_s, (SCREEN_W - acc_s.get_width() - 12, 16))

        if drop_intensity > 0.2:
            pulse_t = current_time * 7
            r_c, b_c = 255, int(lerp(220, 50, drop_intensity))
            g_c = int(lerp(50, 220, (math.sin(pulse_t) + 1) / 2))
            scale = 1.0 + 0.08 * math.sin(pulse_t * 1.5)
            drop_lbl = font_big.render("DROP!!", True, (r_c, g_c, b_c))
            game_surf.blit(drop_lbl, (int(SCREEN_W // 2 - drop_lbl.get_width() * scale // 2), 46))

        ox = random.randint(-shake_x, shake_x) if shake_x > 0 else 0
        oy = random.randint(-shake_y, shake_y) if shake_y > 0 else 0

        if global_alpha < 255:
            final_surf = game_surf.copy()
            final_surf.fill((255, 255, 255, global_alpha), special_flags=pygame.BLEND_RGBA_MULT)
            canvas.blit(final_surf, (ox, oy))
        else:
            canvas.blit(game_surf, (ox, oy))

        last_frame = game_surf.copy()
        present(screen, canvas)

        if not pygame.mixer.music.get_busy() and len(hits) == 0:
            running = False

    return {
        "score": score,
        "max_combo": max_combo,
        "hit": hit_count,
        "miss": miss_count,
        "total": total_notes,
        "acc": acc_pct
    }


# ─── GESTIONE STATI MAIN ───────────────────────────────────────────────────────

def main():
    pygame.mixer.pre_init(44100, -16, 2, 512)
    pygame.init()
    settings = load_settings()
    screen = apply_display(settings)
    canvas = pygame.Surface((SCREEN_W, SCREEN_H))
    pygame.display.set_caption("RHYTHM BLAST")
    clock = pygame.time.Clock()

    font_big = pygame.font.SysFont("Arial", 44, bold=True)
    font_med = pygame.font.SysFont("Arial", 30, bold=True)
    font_small = pygame.font.SysFont("Arial", 18, bold=True)

    state = "HOME"
    selected_level_data = None
    last_stats = None

    while True:
        if state == "HOME":
            pygame.mouse.set_visible(True)
            canvas.fill((6, 3, 14))
            
            title = font_big.render("RHYTHM  BLAST", True, (230, 230, 255))
            canvas.blit(title, (SCREEN_W // 2 - title.get_width() // 2, 150))

            btn_w, btn_h = 300, 60
            rect_select = pygame.Rect(SCREEN_W//2 - btn_w//2, 350, btn_w, btn_h)
            rect_gen = pygame.Rect(SCREEN_W//2 - btn_w//2, 450, btn_w, btn_h)
            rect_settings = pygame.Rect(SCREEN_W//2 - btn_w//2, 550, btn_w, btn_h)

            mx, my = get_ui_mouse(screen)
            click = False

            for event in pygame.event.get():
                if event.type == pygame.QUIT: pygame.quit(); exit()
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1: click = True

            pygame.draw.rect(
                canvas,
                (50, 200, 100) if rect_select.collidepoint(mx, my) else (30, 150, 80),
                rect_select,
                border_radius=10,
            )
            pygame.draw.rect(
                canvas,
                (200, 50, 100) if rect_gen.collidepoint(mx, my) else (150, 30, 80),
                rect_gen,
                border_radius=10,
            )
            pygame.draw.rect(
                canvas,
                (80, 120, 220) if rect_settings.collidepoint(mx, my) else (45, 70, 140),
                rect_settings,
                border_radius=10,
            )
            pygame.draw.rect(
                canvas,
                (80, 120, 220) if rect_settings.collidepoint(mx, my) else (45, 70, 140),
                rect_settings,
                border_radius=10,
            )

            lbl_set = font_med.render("Impostazioni", True, (255, 255, 255))
            canvas.blit(
                lbl_set,
                (
                    rect_settings.centerx - lbl_set.get_width() // 2,
                    rect_settings.centery - lbl_set.get_height() // 2,
                ),
            )

            lbl_sel = font_med.render("Seleziona Livello", True, (255,255,255))
            lbl_gen = font_med.render("Genera Livello", True, (255,255,255))
            
            canvas.blit(lbl_sel, (rect_select.centerx - lbl_sel.get_width()//2, rect_select.centery - lbl_sel.get_height()//2))
            canvas.blit(lbl_gen, (rect_gen.centerx - lbl_gen.get_width()//2, rect_gen.centery - lbl_gen.get_height()//2))

            if click:
                if rect_select.collidepoint(mx, my):
                    state = "SELECT"

                if rect_gen.collidepoint(mx, my):
                    state = "GENERATE"

                if rect_settings.collidepoint(mx, my):
                    state = "SETTINGS"

            present(screen, canvas)
            clock.tick(FPS)

        elif state == "GENERATE":
            filepath = open_file_dialog()
            if filepath:
                canvas.fill((6, 3, 14))
                load_txt = font_med.render("Analisi traccia in corso...", True, (255, 255, 255))
                sub_txt = font_small.render("Potrebbe volerci un po' (Librosa è al lavoro)", True, (150, 150, 150))
                canvas.blit(load_txt, (SCREEN_W//2 - load_txt.get_width()//2, 350))
                canvas.blit(sub_txt, (SCREEN_W//2 - sub_txt.get_width()//2, 400))
                present(screen, canvas)

                filename = os.path.basename(filepath)
                name_only = os.path.splitext(filename)[0]
                dest_audio = os.path.join("audio", filename)
                dest_map = os.path.join("samples", name_only + ".json")

                if not os.path.exists(dest_audio):
                    shutil.copy(filepath, dest_audio)
                
                analyzer.generate_map(dest_audio, output_json=dest_map)
                
            state = "HOME"

        elif state == "SELECT":
            pygame.mouse.set_visible(False)
            levels = get_available_levels()
            
            scroll_y = 0
            target_scroll = 0
            current_preview = None
            
            selecting = True
            while selecting:
                mx, my = get_ui_mouse(screen)
                click = False
                for event in pygame.event.get():
                    if event.type == pygame.QUIT: pygame.quit(); exit()
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                        pygame.mixer.music.fadeout(500)
                        state = "HOME"
                        selecting = False
                    if event.type == pygame.MOUSEWHEEL:
                        target_scroll += event.y * 50
                    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        click = True

                if not selecting: break

                max_scroll = 0
                min_scroll = -max(0, (len(levels) * 90) - (SCREEN_H - 200))
                target_scroll = max(min_scroll, min(max_scroll, target_scroll))
                scroll_y += (target_scroll - scroll_y) * 0.15

                canvas.fill((10, 5, 20))
                title = font_big.render("Seleziona Canzone", True, (200, 200, 255))
                canvas.blit(title, (20, 20))

                hovered_this_frame = None

                for i, (name, a_path, m_path) in enumerate(levels):
                    y_pos = 120 + i * 90 + scroll_y
                    rect = pygame.Rect(40, y_pos, SCREEN_W - 80, 75)
                    
                    is_hovered = rect.collidepoint(mx, my)
                    color = (60, 40, 100) if not is_hovered else (100, 70, 180)
                    
                    if is_hovered:
                        hovered_this_frame = a_path
                        rect.x -= 10
                        if click:
                            selected_level_data = (name, a_path, m_path)
                            pygame.mixer.music.stop()
                            state = "PLAY"
                            selecting = False

                    pygame.draw.rect(screen, color, rect, border_radius=15)
                    lbl = font_med.render(name, True, (255,255,255))
                    canvas.blit(lbl, (rect.x + 20, rect.y + 20))

                if hovered_this_frame != current_preview:
                    current_preview = hovered_this_frame
                    if current_preview:
                        pygame.mixer.music.load(current_preview)
                        pygame.mixer.music.play(fade_ms=500, start=10.0)
                    else:
                        pygame.mixer.music.fadeout(500)

                pygame.draw.circle(screen, (255, 255, 255), (mx, my), 8)
                pygame.draw.circle(screen, (255, 50, 150), (mx, my), 4)

                present(screen, canvas)
                clock.tick(FPS)

        elif state == "PLAY":
            pygame.mouse.set_visible(False)
            name, a_path, m_path = selected_level_data
            result = run_game(canvas, screen, clock, a_path, m_path, settings)

            if result == "RESTART":
                state = "PLAY"
            elif isinstance(result, dict):
                last_stats = result
                state = "RESULTS"
            else:
                state = "SELECT"

        elif state == "RESULTS":
            pygame.mouse.set_visible(True)
            level_name = selected_level_data[0]
            
            rank = save_score(level_name, last_stats["score"])
            
            canvas.fill((6, 3, 14))
            lines = [
                (font_big, "RISULTATI", (230, 230, 255)),
                (font_med, f"Precisione: {last_stats['acc']}%", (200, 255, 255)),
                (font_med, f"Score: {last_stats['score']:,}", (255, 220, 50)),
                (font_med, f"Classifica Personale: #{rank}", (255, 100, 255)),
                (font_small, f"Max combo: {last_stats['max_combo']}×", (120, 255, 130)),
                (font_small, f"Hit: {last_stats['hit']} / {last_stats['total']}", (200, 200, 220)),
                (font_small, f"Miss: {last_stats['miss']}", (255, 80, 80)),
            ]
            y0 = 150
            for fnt, text, col in lines:
                ts = fnt.render(text, True, col)
                canvas.blit(ts, (SCREEN_W // 2 - ts.get_width() // 2, y0))
                y0 += fnt.size("X")[1] + 15

            btn_w, btn_h = 200, 50
            rect_replay = pygame.Rect(SCREEN_W//2 - 220, 600, btn_w, btn_h)
            rect_menu = pygame.Rect(SCREEN_W//2 + 20, 600, btn_w, btn_h)

            waiting = True
            while waiting:
                mx, my = get_ui_mouse(screen)
                click = False
                for event in pygame.event.get():
                    if event.type == pygame.QUIT: pygame.quit(); exit()
                    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1: click = True

                pygame.draw.rect(screen, (50, 150, 200) if rect_replay.collidepoint(mx, my) else (30, 100, 150), rect_replay, border_radius=10)
                pygame.draw.rect(screen, (200, 100, 50) if rect_menu.collidepoint(mx, my) else (150, 70, 30), rect_menu, border_radius=10)

                lbl_r = font_med.render("Rigioca", True, (255,255,255))
                lbl_m = font_med.render("Menu", True, (255,255,255))
                canvas.blit(lbl_r, (rect_replay.centerx - lbl_r.get_width()//2, rect_replay.centery - lbl_r.get_height()//2))
                canvas.blit(lbl_m, (rect_menu.centerx - lbl_m.get_width()//2, rect_menu.centery - lbl_m.get_height()//2))

                if click:
                    if rect_replay.collidepoint(mx, my):
                        state = "PLAY"
                        waiting = False
                    elif rect_menu.collidepoint(mx, my):
                        state = "HOME"
                        waiting = False

                present(screen, canvas)
                clock.tick(30)

        elif state == "SETTINGS":
            pygame.mouse.set_visible(True)

            res_options = [
                (800, 1200),
                (900, 1350),
                (1080, 1620),
                (1200, 1800),
                (1440, 2160),
            ]

            mode_options = ["window", "fullscreen", "borderless"]
            mode_labels = {
                "window": "Finestra",
                "fullscreen": "Schermo intero",
                "borderless": "Senza bordi",
            }

            drag_latency = False
            in_settings = True

            while in_settings:
                clock.tick(FPS)
                mx, my = get_ui_mouse(screen)
                click = False

                slider_rect = pygame.Rect(260, 430, 380, 18)

                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        exit()

                    if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                        save_settings(settings)
                        state = "HOME"
                        in_settings = False

                    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        click = True
                        if slider_rect.collidepoint(mx, my):
                            drag_latency = True

                    if event.type == pygame.MOUSEBUTTONUP:
                        drag_latency = False

                    if event.type == pygame.MOUSEMOTION and drag_latency:
                        t = (mx - slider_rect.x) / max(1, slider_rect.w)
                        settings["audio_latency"] = round(clamp(t, 0.0, 1.0) * 0.300, 3)

                if not in_settings:
                    break

                canvas.fill((6, 3, 14))

                title = font_big.render("IMPOSTAZIONI", True, (230, 230, 255))
                canvas.blit(title, (SCREEN_W // 2 - title.get_width() // 2, 40))

                # ── Risoluzione ──
                cur_res = (settings["window_w"], settings["window_h"])
                if cur_res not in res_options:
                    res_options.append(cur_res)

                res_i = res_options.index(cur_res)

                y_res = 170
                canvas.blit(
                    font_med.render("Risoluzione finestra", True, (200, 200, 220)),
                    (40, y_res),
                )

                rect_res_l = pygame.Rect(480, y_res - 8, 42, 42)
                rect_res_r = pygame.Rect(650, y_res - 8, 42, 42)

                pygame.draw.rect(canvas, (60, 60, 95), rect_res_l, border_radius=8)
                pygame.draw.rect(canvas, (60, 60, 95), rect_res_r, border_radius=8)

                l_txt = font_med.render("<", True, (255, 255, 255))
                r_txt = font_med.render(">", True, (255, 255, 255))

                canvas.blit(l_txt, (rect_res_l.centerx - l_txt.get_width() // 2, rect_res_l.centery - l_txt.get_height() // 2))
                canvas.blit(r_txt, (rect_res_r.centerx - r_txt.get_width() // 2, rect_res_r.centery - r_txt.get_height() // 2))

                res_txt = font_med.render(f"{cur_res[0]} x {cur_res[1]}", True, (255, 220, 80))
                canvas.blit(res_txt, (540, y_res))

                # ── Modalità display ──
                cur_mode = settings["display_mode"]
                mode_i = mode_options.index(cur_mode)

                y_mode = 250
                canvas.blit(
                    font_med.render("Modalità schermo", True, (200, 200, 220)),
                    (40, y_mode),
                )

                rect_mode_l = pygame.Rect(480, y_mode - 8, 42, 42)
                rect_mode_r = pygame.Rect(650, y_mode - 8, 42, 42)

                pygame.draw.rect(canvas, (60, 60, 95), rect_mode_l, border_radius=8)
                pygame.draw.rect(canvas, (60, 60, 95), rect_mode_r, border_radius=8)

                canvas.blit(l_txt, (rect_mode_l.centerx - l_txt.get_width() // 2, rect_mode_l.centery - l_txt.get_height() // 2))
                canvas.blit(r_txt, (rect_mode_r.centerx - r_txt.get_width() // 2, rect_mode_r.centery - r_txt.get_height() // 2))

                mode_txt = font_med.render(mode_labels[cur_mode], True, (255, 220, 80))
                canvas.blit(mode_txt, (540, y_mode))

                # ── Latenza audio manuale ──
                y_lat = 380
                canvas.blit(
                    font_med.render("Delay audio", True, (200, 200, 220)),
                    (40, y_lat),
                )

                lat_ms = int(settings["audio_latency"] * 1000)
                lat_txt = font_med.render(f"{lat_ms} ms", True, (120, 255, 150))
                canvas.blit(lat_txt, (40, y_lat + 45))

                pygame.draw.rect(canvas, (35, 35, 55), slider_rect, border_radius=9)

                lat_t = clamp(settings["audio_latency"] / 0.300, 0.0, 1.0)
                knob_x = slider_rect.x + int(slider_rect.w * lat_t)

                pygame.draw.circle(canvas, (255, 220, 80), (knob_x, slider_rect.centery), 13)

                # ── Calibrazione guidata ──
                rect_cal = pygame.Rect(SCREEN_W // 2 - 220, 540, 440, 60)
                rect_back = pygame.Rect(SCREEN_W // 2 - 220, 630, 440, 60)

                pygame.draw.rect(
                    canvas,
                    (70, 170, 120) if rect_cal.collidepoint(mx, my) else (40, 110, 80),
                    rect_cal,
                    border_radius=10,
                )

                pygame.draw.rect(
                    canvas,
                    (150, 80, 180) if rect_back.collidepoint(mx, my) else (95, 45, 120),
                    rect_back,
                    border_radius=10,
                )

                cal_txt = font_med.render("Calibrazione guidata", True, (255, 255, 255))
                back_txt = font_med.render("Salva e torna indietro", True, (255, 255, 255))

                canvas.blit(cal_txt, (rect_cal.centerx - cal_txt.get_width() // 2, rect_cal.centery - cal_txt.get_height() // 2))
                canvas.blit(back_txt, (rect_back.centerx - back_txt.get_width() // 2, rect_back.centery - back_txt.get_height() // 2))

                if click:
                    if rect_res_l.collidepoint(mx, my):
                        res_i = (res_i - 1) % len(res_options)
                        settings["window_w"], settings["window_h"] = res_options[res_i]
                        screen = apply_display(settings)
                        save_settings(settings)

                    if rect_res_r.collidepoint(mx, my):
                        res_i = (res_i + 1) % len(res_options)
                        settings["window_w"], settings["window_h"] = res_options[res_i]
                        screen = apply_display(settings)
                        save_settings(settings)

                    if rect_mode_l.collidepoint(mx, my):
                        mode_i = (mode_i - 1) % len(mode_options)
                        settings["display_mode"] = mode_options[mode_i]
                        screen = apply_display(settings)
                        save_settings(settings)

                    if rect_mode_r.collidepoint(mx, my):
                        mode_i = (mode_i + 1) % len(mode_options)
                        settings["display_mode"] = mode_options[mode_i]
                        screen = apply_display(settings)
                        save_settings(settings)

                    if rect_cal.collidepoint(mx, my):
                        save_settings(settings)
                        state = "CALIBRATION"
                        in_settings = False

                    if rect_back.collidepoint(mx, my):
                        save_settings(settings)
                        state = "HOME"
                        in_settings = False

                present(screen, canvas)

        elif state == "CALIBRATION":
            correction = run_audio_calibration(canvas, screen, clock, settings)

            if correction is not None:
                settings["audio_latency"] = round(clamp(correction, 0.0, 0.300), 3)
                save_settings(settings)

            state = "SETTINGS"

if __name__ == "__main__":
    main()