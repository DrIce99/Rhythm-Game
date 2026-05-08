import librosa
import numpy as np
from scipy.signal import butter, lfilter
import json
import random

random.seed(None)  # Non-deterministic per ogni run

V_MAP = "Virtual Riot - Stealing Fire"
J_MAP = "samples/" + V_MAP + ".json"
O_MAP = "audio/" + V_MAP + ".mp3"

# ─── FILTRI ────────────────────────────────────────────────────────────────────

def butter_filter(data, cutoff, fs, btype, order=5):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype=btype, analog=False)
    return lfilter(b, a, data)

# ─── BEAT QUANTIZATION (SNAPPING) ──────────────────────────────────────────────

def snap_to_grid(onset_times, beat_grid, tolerance=0.06):
    """
    Allinea gli onset grezzi alla griglia musicale (beat o suddivisioni).
    Se un onset è vicino a una linea della griglia entro la 'tolerance',
    viene "calamitato" su di essa.
    """
    snapped = []
    for t in onset_times:
        if len(beat_grid) == 0:
            break
        # Trova la linea della griglia più vicina
        idx = np.argmin(np.abs(beat_grid - t))
        closest = beat_grid[idx]
        
        # Se è abbastanza vicino al ritmo, lo quantizziamo
        if np.abs(closest - t) <= tolerance:
            snapped.append(closest)
            
    # Rimuoviamo i duplicati (più onset grezzi finiti sullo stesso beat)
    return np.unique(snapped)

# ─── GENERAZIONE MAPPA ─────────────────────────────────────────────────────────

def generate_map(audio_path, output_json=J_MAP):
    print(f"[ANALYZER] Caricamento: {audio_path}")
    y, sr = librosa.load(audio_path)
    hop = 512
    duration = librosa.get_duration(y=y, sr=sr)
    print(f"[ANALYZER] Durata: {duration:.1f}s | SR: {sr}Hz")

    # ── 1. RILEVAMENTO DROP (Spectral Flux + Contrasto) ──────────────────────
    print("[ANALYZER] Calcolo energia e Spectral Flux...")
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    
    # Spectral Flux (quanto cambiano le frequenze nel tempo, ottimo per i synth)
    flux = np.sqrt(np.sum(np.diff(S, axis=1)**2, axis=0))
    flux = np.concatenate(([0], flux)) # Pareggia la lunghezza
    flux_norm = flux / (np.max(flux) + 1e-8)

    # Contrasto di Energia (RMS locale vs RMS globale)
    rms = librosa.feature.rms(S=S, hop_length=hop)[0]
    window_size = int(sr / hop * 4) # Circa 4 secondi di finestra
    local_energy = np.convolve(rms, np.ones(window_size)/window_size, mode='same')
    contrast = rms / (local_energy + 1e-8)
    contrast_norm = contrast / (np.max(contrast) + 1e-8)

    # Score combinato per il drop
    drop_score = (flux_norm * 0.4) + (contrast_norm * 0.6)
    drop_smooth = np.convolve(drop_score, np.ones(10)/10, mode='same')
    
    # Soglia dinamica basata sull'intero brano
    drop_threshold = np.mean(drop_smooth) + np.std(drop_smooth) * 0.5

    drops = []
    start_t = None
    for i, active in enumerate(drop_smooth > drop_threshold):
        t = librosa.frames_to_time(i, sr=sr, hop_length=hop)
        if active and start_t is None:
            start_t = t
        elif not active and start_t is not None:
            # Un drop ora può durare anche solo 1 secondo (più sensibile ai fill/drop brevi)
            if t - start_t > 0.8: 
                drops.append({"start": round(start_t, 3), "end": round(t, 3)})
            start_t = None

    def is_drop(t):
        return any(d['start'] <= t <= d['end'] for d in drops)

    # ── 2. BEAT TRACKING E GRIGLIA MUSICALE ──────────────────────────────────
    print("[ANALYZER] Rilevamento BPM e Groove...")
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop)
    beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=hop)
    
    # Creiamo le suddivisioni (1/4 di beat) per generare una griglia densa ma a tempo
    grid = []
    for i in range(len(beat_times) - 1):
        b1 = beat_times[i]
        b2 = beat_times[i+1]
        step = (b2 - b1) / 4.0
        grid.extend([b1, b1 + step, b1 + step*2, b1 + step*3])
    if len(beat_times) > 0:
        grid.append(beat_times[-1])
    grid_times = np.array(grid)

    # ── 3. RILEVAMENTO ONSET GREZZI ──────────────────────────────────────────
    print("[ANALYZER] Estrazione transienti...")
    bass_audio   = butter_filter(y, 150,  sr, 'low')
    treble_audio = butter_filter(y, 1200, sr, 'high')

    bass_env   = librosa.onset.onset_strength(y=bass_audio, sr=sr, hop_length=hop)
    treble_env = librosa.onset.onset_strength(y=treble_audio, sr=sr, hop_length=hop)

    bass_raw = librosa.onset.onset_detect(onset_envelope=bass_env, sr=sr, hop_length=hop, backtrack=True)
    treble_raw = librosa.onset.onset_detect(onset_envelope=treble_env, sr=sr, hop_length=hop, backtrack=True)

    bass_raw_t = librosa.frames_to_time(bass_raw, sr=sr, hop_length=hop)
    treble_raw_t = librosa.frames_to_time(treble_raw, sr=sr, hop_length=hop)

    # ── 4. QUANTIZZAZIONE AL RITMO (Il trucco per la qualità) ────────────────
    print("[ANALYZER] Quantizzazione delle note sul beat...")
    # Calamitiamo le note grezze sulla nostra griglia di quarti di battuta
    bass_snapped = snap_to_grid(bass_raw_t, grid_times, tolerance=0.08)
    treble_snapped = snap_to_grid(treble_raw_t, grid_times, tolerance=0.08)

    # ── 5. COSTRUZIONE E MERGE DELLA MAPPA ───────────────────────────────────
    all_hits = []
    for t in bass_snapped:
        all_hits.append({"time": float(t), "type": "bass"})
    for t in treble_snapped:
        all_hits.append({"time": float(t), "type": "treble"})
    all_hits.sort(key=lambda x: x['time'])

    final_hits  = []
    skip_set    = set()
    merge_tol   = 0.05  # Tolleranza molto stretta post-snap

    for i in range(len(all_hits)):
        if i in skip_set:
            continue
        curr = all_hits[i]
        merged = False
        if i + 1 < len(all_hits):
            nxt = all_hits[i + 1]
            if (nxt['time'] - curr['time'] <= merge_tol and curr['type'] != nxt['type']):
                final_hits.append({"time": round(curr['time'], 3), "type": "both"})
                skip_set.add(i + 1)
                merged = True
        if not merged:
            final_hits.append({"time": round(curr['time'], 3), "type": curr['type']})

    # ── 6. PROMOZIONE DROP E PULIZIA FINALE ──────────────────────────────────
    cleaned = []
    last_t  = -999.0
    min_gap_s = 0.12  # Gap minimo per evitare spam assurdo

    for i, h in enumerate(final_hits):
        t = h['time']
        
        # Ignora le note troppo vicine tra loro (antispam globale)
        if t - last_t < min_gap_s:
            continue

        in_d = is_drop(t)
        
        # Aumentiamo la densità/difficoltà durante i veri drop
        if h['type'] != 'both' and in_d:
            if random.random() < 0.25: # 25% di chance che una nota diventi "both" nel drop
                h['type'] = 'both'

        cleaned.append(h)
        last_t = t

    # ── 7. STATS & SALVATAGGIO ───────────────────────────────────────────────
    n_bass   = sum(1 for h in cleaned if h['type'] == 'bass')
    n_treble = sum(1 for h in cleaned if h['type'] == 'treble')
    n_both   = sum(1 for h in cleaned if h['type'] == 'both')

    out = {"drops": drops, "hits": cleaned}
    with open(output_json, 'w') as f:
        json.dump(out, f, indent=4)

    print(f"[ANALYZER] ✓ Mappa salvata in: {output_json}")
    if tempo.size > 0:
        print(f"[ANALYZER]   BPM Rilevato: {tempo[0]:.0f}")
    print(f"[ANALYZER]   Totale: {len(cleaned)} note")
    print(f"[ANALYZER]   Bass (F): {n_bass} | Treble (J): {n_treble} | Both: {n_both}")
    print(f"[ANALYZER]   Drop sections: {len(drops)}")
    for d in drops:
        print(f"             {d['start']:.1f}s → {d['end']:.1f}s  ({d['end']-d['start']:.1f}s)")

if __name__ == "__main__":
    generate_map(O_MAP)