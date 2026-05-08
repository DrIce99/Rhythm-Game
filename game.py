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

# ─── COSTANTI ──────────────────────────────────────────────────────────────────

SCREEN_W, SCREEN_H = 600, 800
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
LANE_X = {"bass": 145, "mid": 300, "treble": 455, "both": 300}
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

# ─── SISTEMI DI EFFETTI E UTILITÀ ──────────────────────────────────────────────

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

def draw_helpers(surf, hits, current_time, font_small):
    KEY_LABELS = {"bass": "F", "treble": "J", "mid": "SPACE", "both": "F / J"}
    for hit_type, hx in LANE_X.items():
        base_color = COLORS[hit_type]
        nearest_ttf = None
        for h in hits:
            if h['type'] == hit_type:
                ttf = h['time'] - current_time
                if 0.0 < ttf < 0.7:
                    nearest_ttf = ttf
                    break
        if nearest_ttf is not None:
            proximity = 1.0 - (nearest_ttf / 0.7)
            radius    = int(32 + proximity * 12)
            thickness = int(2  + proximity * 3)
            bright = tuple(min(255, int(c * (0.55 + 0.45 * proximity))) for c in base_color)
        else:
            radius, thickness = 30, 2
            bright = tuple(max(20, c // 3) for c in base_color)
            
        pygame.draw.circle(surf, bright, (hx, HIT_ZONE_Y), radius, thickness)
        pygame.draw.circle(surf, tuple(c // 2 for c in bright), (hx, HIT_ZONE_Y), 4)
        lbl = font_small.render(KEY_LABELS[hit_type], True, bright)
        surf.blit(lbl, (hx - lbl.get_width() // 2, HIT_ZONE_Y + radius + 5))

def draw_notes(surf, hits, current_time, current_speed, dyn_vanish_y):
    for h in hits:
        ttf  = h['time'] - current_time
        prog = 1.0 - (ttf * current_speed / 7.0)
        if not (0.0 <= prog <= 1.12): continue
        
        size     = int(5 + prog * 34)
        target_x = LANE_X[h['type']]
        cx       = SCREEN_W // 2
        
        x_pos    = int(cx + (target_x - cx) * prog)
        y_pos    = int(dyn_vanish_y + (HIT_ZONE_Y - dyn_vanish_y) * prog)
        color    = COLORS[h['type']]
        
        if size > 6:
            glow_r = size + 10
            gc = tuple(c // 4 for c in color)
            pygame.draw.circle(surf, gc, (x_pos, y_pos), glow_r)
            
        pygame.draw.circle(surf, color, (x_pos, y_pos), max(2, size))
        pygame.draw.circle(surf, tuple(min(255, c + 80) for c in color), (x_pos, y_pos), max(2, size), 2)
        if size > 12:
            hi = max(1, size // 4)
            pygame.draw.circle(surf, (240, 240, 255), (x_pos - hi, y_pos - hi), hi)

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

def run_game(screen, clock, audio_file, map_file):
    font       = pygame.font.SysFont("Arial", 22, bold=True)
    font_big   = pygame.font.SysFont("Arial", 44, bold=True)
    font_small = pygame.font.SysFont("Arial", 15, bold=True)
    font_judge = pygame.font.SysFont("Arial", 30, bold=True)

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
    score, combo, max_combo, hit_count, miss_count = 0, 0, 0, 0, 0
    drop_intensity, beat_flash = 0.0, 0.0
    shake_x = shake_y = 0
    was_in_drop = False

    current_speed = BASE_SPEED
    global_alpha = 0

    # PIPELINE AUDIO FFT
    window_size = 2048
    bands = 32
    spectrum_bars = np.zeros(bands)
    display_bars = np.zeros(bands)
    fft_fps_timer = 0
    bass_energy = 0.0
    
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
        
        raw_pos = pygame.mixer.music.get_pos()
        if raw_pos == -1:
            running = False
            continue
            
        current_time = (raw_pos / 1000.0) - AUDIO_LATENCY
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
                pygame.mixer.music.stop()
                return None

            key_blue_pressed = False
            key_red_pressed  = False

            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_f, pygame.K_SPACE): key_blue_pressed = True
                if event.key == pygame.K_j: key_red_pressed = True
            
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

        particles  = [p for p in particles  if p.update()]
        shockwaves = [s for s in shockwaves if s.update()]
        judgments  = [j for j in judgments  if j.update()]
        drop_rings = [d for d in drop_rings if d.update()]

        for h in hits[:]:
            if h['time'] - current_time < -WIN_OK:
                hits.remove(h)
                combo = 0
                miss_count += 1
                judgments.append(JudgmentText("MISS", LANE_X[h['type']], HIT_ZONE_Y - 50))

        if global_alpha < 255: global_alpha = min(255, global_alpha + 5)

        # ─── DISEGNO CON ALPHA E DEFORMAZIONE ───
        game_surf = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        
        draw_background(game_surf, drop_intensity, beat_flash, dynamic_vanish_y)
        draw_perspective(game_surf, drop_intensity, dynamic_vanish_y, bass_energy)
        draw_fourier_tunnel(game_surf, display_bars, drop_intensity, dynamic_vanish_y, bass_energy)
        
        for dr in drop_rings: dr.draw(game_surf)
        draw_notes(game_surf, hits, current_time, current_speed, dynamic_vanish_y)
        draw_helpers(game_surf, hits, current_time, font_small)
        
        for sw in shockwaves: sw.draw(game_surf)
        for p in particles: p.draw(game_surf)
        for j in judgments: j.draw(game_surf, font_judge)

        # HUD
        game_surf.blit(font.render(f"SCORE  {score:,}", True, (230, 230, 255)), (16, 16))
        cc = (255, 210, 30) if combo >= 20 else (120, 255, 130) if combo >= 10 else (160, 160, 190)
        game_surf.blit(font.render(f"COMBO  {combo}×", True, cc), (16, 44))
        acc_pct = int(hit_count / total_notes * 100) if total_notes > 0 else 0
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
            screen.blit(final_surf, (ox, oy))
        else:
            screen.blit(game_surf, (ox, oy))
        
        pygame.display.flip()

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
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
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
            screen.fill((6, 3, 14))
            
            title = font_big.render("RHYTHM  BLAST", True, (230, 230, 255))
            screen.blit(title, (SCREEN_W // 2 - title.get_width() // 2, 150))

            btn_w, btn_h = 300, 60
            rect_select = pygame.Rect(SCREEN_W//2 - btn_w//2, 350, btn_w, btn_h)
            rect_gen = pygame.Rect(SCREEN_W//2 - btn_w//2, 450, btn_w, btn_h)

            mx, my = pygame.mouse.get_pos()
            click = False

            for event in pygame.event.get():
                if event.type == pygame.QUIT: pygame.quit(); exit()
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1: click = True

            pygame.draw.rect(screen, (50, 200, 100) if rect_select.collidepoint(mx, my) else (30, 150, 80), rect_select, border_radius=10)
            pygame.draw.rect(screen, (200, 50, 100) if rect_gen.collidepoint(mx, my) else (150, 30, 80), rect_gen, border_radius=10)

            lbl_sel = font_med.render("Seleziona Livello", True, (255,255,255))
            lbl_gen = font_med.render("Genera Livello", True, (255,255,255))
            
            screen.blit(lbl_sel, (rect_select.centerx - lbl_sel.get_width()//2, rect_select.centery - lbl_sel.get_height()//2))
            screen.blit(lbl_gen, (rect_gen.centerx - lbl_gen.get_width()//2, rect_gen.centery - lbl_gen.get_height()//2))

            if click:
                if rect_select.collidepoint(mx, my): state = "SELECT"
                if rect_gen.collidepoint(mx, my): state = "GENERATE"

            pygame.display.flip()
            clock.tick(FPS)

        elif state == "GENERATE":
            filepath = open_file_dialog()
            if filepath:
                screen.fill((6, 3, 14))
                load_txt = font_med.render("Analisi traccia in corso...", True, (255, 255, 255))
                sub_txt = font_small.render("Potrebbe volerci un po' (Librosa è al lavoro)", True, (150, 150, 150))
                screen.blit(load_txt, (SCREEN_W//2 - load_txt.get_width()//2, 350))
                screen.blit(sub_txt, (SCREEN_W//2 - sub_txt.get_width()//2, 400))
                pygame.display.flip()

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
                mx, my = pygame.mouse.get_pos()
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

                screen.fill((10, 5, 20))
                title = font_big.render("Seleziona Canzone", True, (200, 200, 255))
                screen.blit(title, (20, 20))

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
                    screen.blit(lbl, (rect.x + 20, rect.y + 20))

                if hovered_this_frame != current_preview:
                    current_preview = hovered_this_frame
                    if current_preview:
                        pygame.mixer.music.load(current_preview)
                        pygame.mixer.music.play(fade_ms=500, start=10.0)
                    else:
                        pygame.mixer.music.fadeout(500)

                pygame.draw.circle(screen, (255, 255, 255), (mx, my), 8)
                pygame.draw.circle(screen, (255, 50, 150), (mx, my), 4)

                pygame.display.flip()
                clock.tick(FPS)

        elif state == "PLAY":
            pygame.mouse.set_visible(False)
            name, a_path, m_path = selected_level_data
            last_stats = run_game(screen, clock, a_path, m_path)
            state = "RESULTS" if last_stats else "SELECT"

        elif state == "RESULTS":
            pygame.mouse.set_visible(True)
            level_name = selected_level_data[0]
            
            rank = save_score(level_name, last_stats["score"])
            
            screen.fill((6, 3, 14))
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
                screen.blit(ts, (SCREEN_W // 2 - ts.get_width() // 2, y0))
                y0 += fnt.size("X")[1] + 15

            btn_w, btn_h = 200, 50
            rect_replay = pygame.Rect(SCREEN_W//2 - 220, 600, btn_w, btn_h)
            rect_menu = pygame.Rect(SCREEN_W//2 + 20, 600, btn_w, btn_h)

            waiting = True
            while waiting:
                mx, my = pygame.mouse.get_pos()
                click = False
                for event in pygame.event.get():
                    if event.type == pygame.QUIT: pygame.quit(); exit()
                    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1: click = True

                pygame.draw.rect(screen, (50, 150, 200) if rect_replay.collidepoint(mx, my) else (30, 100, 150), rect_replay, border_radius=10)
                pygame.draw.rect(screen, (200, 100, 50) if rect_menu.collidepoint(mx, my) else (150, 70, 30), rect_menu, border_radius=10)

                lbl_r = font_med.render("Rigioca", True, (255,255,255))
                lbl_m = font_med.render("Menu", True, (255,255,255))
                screen.blit(lbl_r, (rect_replay.centerx - lbl_r.get_width()//2, rect_replay.centery - lbl_r.get_height()//2))
                screen.blit(lbl_m, (rect_menu.centerx - lbl_m.get_width()//2, rect_menu.centery - lbl_m.get_height()//2))

                if click:
                    if rect_replay.collidepoint(mx, my):
                        state = "PLAY"
                        waiting = False
                    elif rect_menu.collidepoint(mx, my):
                        state = "HOME"
                        waiting = False

                pygame.display.flip()
                clock.tick(30)

if __name__ == "__main__":
    main()