"""
V6 Agent Self-Audition & Bar-Level Spectral Residual Engine (`band-tab-ai audition`):
Zero external synth dependencies (pure NumPy/SciPy Karplus-Strong plucked-string guitar/bass
+ synthesized rock drumkit + warm pad), enabling any AI Agent to:
1. Render its transcribed BandScore into crisp audio (`synth_lead.wav`, `synth_guitars.wav`, `synth_full.wav`)
2. Compute bar-by-bar spectral residual against the isolated original stems (`guitar_center.wav` & `guitar.wav`)
3. Automatically pinpoint the Top-K highest-mismatch bars/windows (catching missed notes, sparse rhythm,
   wrong octaves, or clashes BEFORE handing the .gp file to the human guitarist!)
4. Export stereo A/B clips (Left ear = Original stem, Right ear = Agent synth) + sequential Orig-then-Synth
   MP3 clips ready for human spot-checking or multimodal audio-LLM self-critique.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from .microscope import _cqt_semitone_36bpo, midi_to_name, resolve_lead_channel
from .rhythm import audit_rhythm, review_location, sounding_notes
from .schema import BandScore, BarMeta, NoteEvent, TrackScore


def _midi_to_hz(midi_pitch: int) -> float:
    return float(440.0 * (2.0 ** ((midi_pitch - 69) / 12.0)))


def _synth_plucked_note(
    freq: float,
    dur_sec: float,
    sr: int = 22050,
    velocity: int = 96,
    overdrive: float = 1.8,
    palm_mute: bool = False,
    vibrato: bool = False,
    bend_semitones: float = 0.0,
    bend_release: bool = False,
    bend_pre: bool = False,
    slide_type: str | None = None,
    soft_attack: bool = False,
    dead_note: bool = False,
    harmonic: str | None = None,
) -> np.ndarray:
    """
    Fast, expressive plucked-string electric guitar/bass synthesizer (pure NumPy, zero external deps).
    Renders bends (up / release / pre-bend), slide-ins, legato H/P soft attacks, palm mutes,
    dead notes (X), natural harmonics, vibrato, and warm tanh overdrive for realistic A/B auditioning.
    """
    n_samples = max(64, int(round(dur_sec * sr)))
    t = np.arange(n_samples, dtype=np.float32) / float(sr)
    gain = (max(20, min(127, velocity)) / 127.0) * 0.32

    if dead_note:
        rng = np.random.default_rng(int(freq * 37) + n_samples)
        n_d = min(n_samples, int(0.055 * sr))
        td = np.arange(n_d, dtype=np.float32) / float(sr)
        thump = (0.65 * rng.standard_normal(n_d).astype(np.float32) + 0.35 * np.sin(2.0 * np.pi * 180.0 * td)) * np.exp(-td * 65.0)
        out = np.zeros(n_samples, dtype=np.float32)
        out[:n_d] = thump * gain * 0.85
        return out

    # Pitch modulation (pre-bend / bend / bend-release / slide-in / vibrato)
    inst_freq = np.full(n_samples, freq, dtype=np.float32)
    if bend_semitones > 0.05:
        if bend_pre and bend_release:
            rel_t = np.clip((t - dur_sec * 0.30) / max(0.08, dur_sec * 0.45), 0.0, 1.0)
            semi_curve = bend_semitones * (1.0 - rel_t)
        elif bend_pre:
            semi_curve = np.full(n_samples, bend_semitones, dtype=np.float32)
        elif bend_release:
            up_t = np.clip(t / max(0.07, dur_sec * 0.35), 0.0, 1.0)
            dn_t = np.clip((t - dur_sec * 0.55) / max(0.07, dur_sec * 0.35), 0.0, 1.0)
            semi_curve = bend_semitones * np.clip(up_t - dn_t, 0.0, 1.0)
        else:
            ramp = np.clip(t / max(0.08, min(0.22, dur_sec * 0.45)), 0.0, 1.0)
            semi_curve = bend_semitones * ramp
        inst_freq *= (2.0 ** (semi_curve / 12.0)).astype(np.float32)

    if slide_type in ("into_below", "into_above"):
        s_ramp = np.clip(t / min(0.09, dur_sec * 0.35), 0.0, 1.0)
        s_off = (-3.0 if slide_type == "into_below" else 3.0) * (1.0 - s_ramp)
        inst_freq *= (2.0 ** (s_off / 12.0)).astype(np.float32)

    if vibrato and dur_sec >= 0.25:
        vib_env = np.clip((t - 0.08) / 0.12, 0.0, 1.0)
        inst_freq *= (1.0 + 0.012 * vib_env * np.sin(2.0 * np.pi * 5.6 * t)).astype(np.float32)

    phase = 2.0 * np.pi * np.cumsum(inst_freq) / float(sr)

    decay_rate = 14.0 if palm_mute else (1.5 if harmonic else (2.4 if freq < 200.0 else 3.2))
    atk_tc = 0.012 if soft_attack else 0.004
    env = (1.0 - np.exp(-t / atk_tc)) * np.exp(-t * decay_rate)
    rel = min(int(0.015 * sr), n_samples // 4)
    if rel > 1:
        env[-rel:] *= np.linspace(1.0, 0.0, rel, dtype=np.float32)

    if harmonic:
        sig = 0.85 * np.sin(2.0 * phase) + 0.15 * np.sin(phase)
    elif palm_mute:
        sig = 0.78 * np.sin(phase) + 0.28 * np.sin(2.0 * phase)
    else:
        sig = (
            0.65 * np.sin(phase)
            + 0.36 * np.sin(2.0 * phase) * np.exp(-t * 1.4)
            + 0.18 * np.sin(3.0 * phase) * np.exp(-t * 2.5)
            + 0.09 * np.sin(4.0 * phase) * np.exp(-t * 4.0)
        )

    # Pick-attack transient burst (suppressed for legato Hammer-On / Pull-Off!)
    if not soft_attack and not harmonic:
        atk_n = min(int(0.008 * sr), n_samples)
        if atk_n > 4:
            rng = np.random.default_rng(int(freq * 100) + n_samples)
            burst = rng.standard_normal(atk_n).astype(np.float32) * np.linspace(0.25, 0.0, atk_n, dtype=np.float32)
            sig[:atk_n] += burst

    sig = sig * env
    if overdrive > 1.0 and not harmonic:
        sig = np.tanh(sig * overdrive) / np.tanh(overdrive)

    return (sig * gain).astype(np.float32)


def _synth_drum_hit(pitch: int, sr: int = 22050, velocity: int = 100) -> np.ndarray:
    """Lightweight percussive synthesis for Kick (36), Snare (38), Hi-Hat (42/46), Cymbals (49/51), Toms."""
    rng = np.random.default_rng(pitch * 13 + velocity)
    gain = (max(20, min(127, velocity)) / 127.0) * 0.35
    if pitch in (35, 36):  # Kick
        n = int(0.18 * sr)
        t = np.arange(n, dtype=np.float32) / sr
        f = 135.0 * np.exp(-t * 26.0) + 46.0
        sig = np.sin(2.0 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 14.0)
        return (sig * gain * 1.25).astype(np.float32)
    if pitch in (37, 38, 40):  # Snare
        n = int(0.16 * sr)
        t = np.arange(n, dtype=np.float32) / sr
        body = np.sin(2.0 * np.pi * 190.0 * t) * np.exp(-t * 24.0)
        noise = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 18.0)
        return ((0.45 * body + 0.55 * noise) * gain).astype(np.float32)
    if pitch in (42, 44):  # Closed HH
        n = int(0.06 * sr)
        t = np.arange(n, dtype=np.float32) / sr
        noise = rng.standard_normal(n).astype(np.float32)
        noise = np.diff(noise, prepend=0.0)
        return (noise * np.exp(-t * 55.0) * gain * 0.45).astype(np.float32)
    if pitch in (46, 49, 51, 52, 53, 57):  # Open HH / Ride / Crash
        dur = 0.45 if pitch in (49, 57) else 0.22
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float32) / sr
        noise = np.diff(rng.standard_normal(n).astype(np.float32), prepend=0.0)
        return (noise * np.exp(-t * (6.0 if pitch in (49, 57) else 13.0)) * gain * 0.42).astype(np.float32)
    # Toms
    tom_f = {41: 85.0, 43: 98.0, 45: 118.0, 47: 140.0, 48: 165.0, 50: 195.0}.get(pitch, 120.0)
    n = int(0.22 * sr)
    t = np.arange(n, dtype=np.float32) / sr
    f = tom_f * (1.0 + 0.35 * np.exp(-t * 18.0))
    return (np.sin(2.0 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 11.0) * gain * 0.9).astype(np.float32)


def synthesize_track(
    track: TrackScore, total_sec: float, sr: int = 22050, bars: list[BarMeta] | None = None,
) -> np.ndarray:
    """Render a single TrackScore into a mono float32 waveform."""
    buf = np.zeros(int(round((total_sec + 1.5) * sr)), dtype=np.float32)
    if not track.notes:
        return buf

    sorted_notes = sounding_notes(track, bars)
    if track.is_percussion:
        for n in sorted_notes:
            s0 = max(0, int(round(n.start_sec * sr)))
            hit = _synth_drum_hit(n.pitch, sr=sr, velocity=n.velocity)
            s1 = min(len(buf), s0 + len(hit))
            if s1 > s0:
                buf[s0:s1] += hit[: s1 - s0]
        return buf

    role = track.role
    overdrive = 2.0 if role == "lead_guitar" else (2.2 if role == "rhythm_guitar" else (1.2 if role == "bass" else 1.0))

    prev_hopo_end = -1.0
    for n in sorted_notes:
        s0 = max(0, int(round(n.start_sec * sr)))
        dur = max(0.06, (n.end_sec - n.start_sec) if n.end_sec > n.start_sec else 0.25)
        if n.let_ring:
            dur = max(dur, 0.85)
        is_legato_dest = (prev_hopo_end >= 0.0 and abs(n.start_sec - prev_hopo_end) <= 0.07)
        prev_hopo_end = n.end_sec if n.hammer_pull else -1.0
        freq = _midi_to_hz(n.pitch)
        if role in ("keyboard", "vocal"):
            # Smooth warm pad / vocal melody tone
            n_sam = max(64, int(round(dur * sr)))
            t = np.arange(n_sam, dtype=np.float32) / sr
            atk = 0.03 if role == "vocal" else 0.12
            env = np.minimum(1.0, t / atk) * np.minimum(1.0, (dur - t) / max(0.03, atk))
            env = np.clip(env, 0.0, 1.0)
            tone = (0.72 * np.sin(2 * np.pi * freq * t) + 0.24 * np.sin(4 * np.pi * freq * t) + 0.08 * np.sin(6 * np.pi * freq * t)) * env * (n.velocity / 127.0) * (0.24 if role == "vocal" else 0.18)
        else:
            tone = _synth_plucked_note(
                freq=freq,
                dur_sec=dur,
                sr=sr,
                velocity=n.velocity,
                overdrive=overdrive,
                palm_mute=n.palm_mute,
                vibrato=n.vibrato,
                bend_semitones=n.bend_semitones if n.bend else 0.0,
                bend_release=n.bend_release,
                bend_pre=n.bend_pre,
                slide_type=n.slide_type if n.slide else None,
                soft_attack=is_legato_dest,
                dead_note=n.dead_note,
                harmonic=n.harmonic,
            )
        s1 = min(len(buf), s0 + len(tone))
        if s1 > s0:
            buf[s0:s1] += tone[: s1 - s0]

    peak = float(np.max(np.abs(buf)))
    if peak > 0.92:
        buf *= 0.92 / peak
    return buf


def _try_export_mp3(wav_path: Path, mp3_path: Path) -> Path | None:
    if not shutil.which("ffmpeg"):
        return None
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_path), "-b:a", "192k", str(mp3_path)]
    try:
        subprocess.run(cmd, check=True, timeout=30)
        return mp3_path
    except Exception:
        return None


def _bar_cqt_similarity(
    orig_sig: np.ndarray,
    synth_sig: np.ndarray,
    sr: int,
    score: BandScore,
    fmin_midi: int = 40,
    fmax_midi: int = 76,
) -> list[dict]:
    """Compute per-bar exact-pitch CQT cosine similarity & residual score between original stem and synth."""
    n_semi = fmax_midi - fmin_midi + 1
    hop = 256
    C_orig = _cqt_semitone_36bpo(orig_sig, sr, fmin_midi, n_semi, hop)
    C_syn = _cqt_semitone_36bpo(synth_sig, sr, fmin_midi, n_semi, hop)
    n_frames = min(C_orig.shape[1], C_syn.shape[1])
    C_orig, C_syn = C_orig[:, :n_frames], C_syn[:, :n_frames]
    times = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop)

    results = []
    for bm in score.grid.bars:
        idx = np.where((times >= bm.start_sec) & (times < bm.end_sec))[0]
        if not len(idx):
            results.append({"bar": bm.bar_num, "start_sec": bm.start_sec, "end_sec": bm.end_sec,
                            "cosine": 0.0, "residual": 1.0, "orig_energy": 0.0})
            continue
        vo = C_orig[:, idx]
        vs = C_syn[:, idx]
        orig_e = float(np.sqrt(np.mean(vo ** 2)))
        # Frame-averaged normalized cosine across the bar (exact pitch, NOT octave-collapsed chroma!)
        fo = vo.reshape(-1)
        fs = vs.reshape(-1)
        denom = float(np.linalg.norm(fo) * np.linalg.norm(fs))
        cos = float(np.dot(fo, fs) / denom) if denom > 1e-6 else (1.0 if orig_e < 0.05 else 0.0)
        results.append({
            "bar": bm.bar_num,
            "start_sec": bm.start_sec,
            "end_sec": bm.end_sec,
            "cosine": round(cos, 4),
            "residual": round(1.0 - cos, 4),
            "orig_energy": round(orig_e, 4),
        })
    return results


def _compute_window_diagnostics(
    orig_sig: np.ndarray,
    synth_sig: np.ndarray,
    sr: int,
    score: BandScore,
    windows: list[dict],
    fmin_midi: int = 40,
    fmax_midi: int = 76,
    max_items_per_window: int = 12,
) -> dict[str, dict]:
    """
    Compute structured per-8th-note Missing & Extra note diagnostics for high-residual windows.
    Enables vision+code Harnesses (Claude Code, Codex, DeepSeek) without native audio listening
    to self-correct missed notes, octave slips, and spurious extra notes directly from JSON!
    """
    n_semi = fmax_midi - fmin_midi + 1
    hop = 256
    C_o = _cqt_semitone_36bpo(orig_sig, sr, fmin_midi, n_semi, hop)
    C_s = _cqt_semitone_36bpo(synth_sig, sr, fmin_midi, n_semi, hop)
    n_frames = min(C_o.shape[1], C_s.shape[1])
    C_o, C_s = C_o[:, :n_frames], C_s[:, :n_frames]

    # Suppress 2nd harmonic (+12st) so diagnostics point to true fundamentals!
    def _suppress_2nd(mat: np.ndarray) -> np.ndarray:
        out = mat.copy()
        for i in range(12, n_semi):
            out[i] = np.maximum(0.0, out[i] - 0.55 * mat[i - 12])
        return out

    Fo = _suppress_2nd(C_o)
    Fs = _suppress_2nd(C_s)
    times = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop)

    # Normalize both matrices to their 98th percentile so relative energies are directly comparable
    scale_o = max(float(np.percentile(Fo, 98)), 1e-4)
    scale_s = max(float(np.percentile(Fs, 98)), 1e-4)
    Fo_n = Fo / scale_o
    Fs_n = Fs / scale_s

    diagnostics: dict[str, dict] = {}
    for w in windows:
        b0, b1 = int(w["bar_start"]), int(w["bar_end"])
        tag = f"B{b0:03d}_{b1:03d}"
        missing: list[dict] = []
        extra: list[dict] = []

        for b in range(b0, b1 + 1):
            if b < 1 or b > len(score.grid.bars):
                continue
            bm = score.grid.bars[b - 1]
            bd = (bm.end_sec - bm.start_sec) / 8.0
            for e in range(8):
                ws, we = bm.start_sec + e * bd, bm.start_sec + (e + 1) * bd
                idx = np.where((times >= ws) & (times < we))[0]
                if not len(idx):
                    continue
                vo = np.mean(Fo_n[:, idx], axis=1)
                vs = np.mean(Fs_n[:, idx], axis=1)
                beat_lbl = round(1.0 + e * 0.5, 1)

                # Missing: strong fundamental in original (>0.45), weak/absent in synth (<0.18)
                top_o = int(np.argmax(vo))
                if vo[top_o] >= 0.45 and vs[top_o] < 0.18:
                    missing.append({
                        "bar": b,
                        "beat": beat_lbl,
                        "note": midi_to_name(fmin_midi + top_o),
                        "midi": fmin_midi + top_o,
                        "orig_strength": round(float(vo[top_o]), 2),
                        "synth_strength": round(float(vs[top_o]), 2),
                    })

                # Extra / Wrong: strong in synth (>0.45), weak/absent in original (<0.18)
                top_s = int(np.argmax(vs))
                if vs[top_s] >= 0.45 and vo[top_s] < 0.18:
                    extra.append({
                        "bar": b,
                        "beat": beat_lbl,
                        "note": midi_to_name(fmin_midi + top_s),
                        "midi": fmin_midi + top_s,
                        "orig_strength": round(float(vo[top_s]), 2),
                        "synth_strength": round(float(vs[top_s]), 2),
                    })

        missing.sort(key=lambda x: x["orig_strength"], reverse=True)
        extra.sort(key=lambda x: x["synth_strength"], reverse=True)
        diagnostics[tag] = {
            "missing_in_score": missing[:max_items_per_window],
            "extra_or_wrong_in_score": extra[:max_items_per_window],
        }
    return diagnostics


def _compute_global_slot_metrics(
    orig_sig: np.ndarray,
    synth_sig: np.ndarray,
    sr: int,
    score: BandScore,
    fmin_midi: int = 40,
    fmax_midi: int = 76,
    orig_cqt_override: np.ndarray | None = None,
) -> dict:
    """
    Compute mutually balancing anti-Goodhart accuracy metrics across all active 8th-note slots:
    - `missing_rate_pct` (Recall penalty: catches sparse rhythms / dropped pedal notes)
    - `extra_rate_pct` (Precision penalty: catches spurious notes / wrong pitches)
    - `onset_f1_pct` (Timing accuracy: onset alignment between original stem & synthesized score)
    """
    n_semi = fmax_midi - fmin_midi + 1
    hop = 256
    C_o = orig_cqt_override if orig_cqt_override is not None else _cqt_semitone_36bpo(orig_sig, sr, fmin_midi, n_semi, hop)
    C_s = _cqt_semitone_36bpo(synth_sig, sr, fmin_midi, n_semi, hop)
    n_frames = min(C_o.shape[1], C_s.shape[1])
    C_o, C_s = C_o[:, :n_frames], C_s[:, :n_frames]

    def _sup2(mat: np.ndarray) -> np.ndarray:
        out = mat.copy()
        for i in range(12, n_semi):
            out[i] = np.maximum(0.0, out[i] - 0.55 * mat[i - 12])
        return out

    Fo = _sup2(C_o)
    Fs = _sup2(C_s)
    times = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop)
    scale_o = max(float(np.percentile(Fo, 98)), 1e-4)
    scale_s = max(float(np.percentile(Fs, 98)), 1e-4)
    Fo_n = Fo / scale_o
    Fs_n = Fs / scale_s

    active_orig_slots = 0
    active_syn_slots = 0
    missing_slots = 0
    extra_slots = 0

    for bm in score.grid.bars:
        bd = (bm.end_sec - bm.start_sec) / 8.0
        for e in range(8):
            idx = np.where((times >= bm.start_sec + e * bd) & (times < bm.start_sec + (e + 1) * bd))[0]
            if not len(idx):
                continue
            vo = np.mean(Fo_n[:, idx], axis=1)
            vs = np.mean(Fs_n[:, idx], axis=1)
            top_o, top_s = int(np.argmax(vo)), int(np.argmax(vs))
            # Check strong original slots (also tolerate 1-semitone vibrato/bend skirt in synth)
            if vo[top_o] >= 0.50:
                active_orig_slots += 1
                s_lo, s_hi = max(0, top_o - 1), min(n_semi, top_o + 2)
                if float(np.max(vs[s_lo:s_hi])) < 0.18:
                    missing_slots += 1
            if vs[top_s] >= 0.45:
                active_syn_slots += 1
                o_lo, o_hi = max(0, top_s - 1), min(n_semi, top_s + 2)
                if float(np.max(vo[o_lo:o_hi])) < 0.18:
                    extra_slots += 1

    # Onset F1 computed from CQT spectral flux peaks (immune to raw background bleed noise!)
    def _cqt_onsets(mat: np.ndarray) -> np.ndarray:
        flux = np.mean(np.maximum(0.0, np.diff(mat, axis=1, prepend=mat[:, :1])), axis=0)
        if np.max(flux) < 1e-6:
            return np.array([])
        pk = librosa.util.peak_pick(flux, pre_max=3, post_max=3, pre_avg=5, post_avg=5, delta=float(np.percentile(flux, 75)) * 0.45, wait=4)
        return times[pk] if len(pk) else np.array([])

    on_o = _cqt_onsets(Fo_n)
    on_s = _cqt_onsets(Fs_n)
    tp = 0
    used_s: set[int] = set()
    for t_o in on_o:
        best_j = None
        best_d = 0.085
        for j, t_s in enumerate(on_s):
            if j in used_s:
                continue
            d = abs(float(t_o - t_s))
            if d <= best_d:
                best_d = d
                best_j = j
        if best_j is not None:
            used_s.add(best_j)
            tp += 1
    prec = tp / max(1, len(on_s))
    rec = tp / max(1, len(on_o))
    onset_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return {
        "active_orig_slots": active_orig_slots,
        "active_synth_slots": active_syn_slots,
        "missing_slots": missing_slots,
        "extra_slots": extra_slots,
        "missing_rate_pct": round(100.0 * missing_slots / max(1, active_orig_slots), 1) if active_orig_slots else 0.0,
        "extra_rate_pct": round(100.0 * extra_slots / max(1, active_syn_slots), 1) if active_syn_slots else 0.0,
        "onset_f1_pct": round(100.0 * onset_f1, 1),
    }


def _rhythm_clip(
    result: dict, score: BandScore, work: Path, out: Path, render: np.ndarray,
    sr: int, explicit_range: tuple[int, int] | None,
) -> None:
    """Write one isolated A/B clip per reference, independent of guitar CQT ranking."""
    if not result["stem"] or not result["bars_checked"]:
        return
    bars = score.grid.bars
    if explicit_range:
        first, last = max(1, explicit_range[0]), min(len(bars), explicit_range[1])
    elif result["differences"]:
        first, _ = review_location(result)
        last = min(len(bars), first + 1)
    else:
        return
    if first > last:
        return
    t0, t1 = max(0, bars[first - 1].start_sec), bars[last - 1].end_sec
    with sf.SoundFile(work / result["stem"]) as src:
        if t0 >= src.frames / src.samplerate:
            return
        src.seek(max(0, round(t0 * src.samplerate)))
        ref = src.read(round((t1 - t0) * src.samplerate), dtype="float32", always_2d=True).mean(axis=1)
        if src.samplerate != sr:
            ref = librosa.resample(ref, orig_sr=src.samplerate, target_sr=sr)
    play = render[round(t0 * sr):round(t1 * sr)]
    n = min(len(ref), len(play))
    if n:
        pair = np.column_stack((ref[:n], play[:n]))
        pair *= 0.8 / np.maximum(1e-4, np.abs(pair).max(axis=0))
        path = out / f"rhythm_{Path(result['stem']).stem}_B{first:03d}_{last:03d}.wav"
        sf.write(path, pair, sr)
        result["ab_stereo"] = str(path)


def run_audition(
    score: BandScore,
    work_dir: str | Path,
    out_dir: str | Path | None = None,
    top_k_windows: int = 4,
    window_bars: int = 4,
    explicit_range: tuple[int, int] | None = None,
    sr: int = 22050,
    lead_channel: str = "auto",
) -> dict:
    """
    Synthesize BandScore, compute bar-by-bar exact-pitch CQT residuals against isolated stems,
    plot residual_overview.png, and export Stereo A/B (L=Original, R=Synth) + Sequential MP3 clips
    for the Top-K highest-residual windows so the Agent or guitarist can instantly spot errors!
    """
    work = Path(work_dir).resolve()
    out = Path(out_dir or (work / "audition")).resolve()
    out.mkdir(parents=True, exist_ok=True)

    total_sec = score.grid.bars[-1].end_sec if score.grid.bars else 10.0

    # Render every part once. Keep simultaneous guitar parts even if their roles coincide.
    rhythm = audit_rhythm(score, work, lead_channel)
    y_lead = np.zeros(round((total_sec + 1.5) * sr), dtype=np.float32)
    y_guitars = np.zeros_like(y_lead)
    y_full = np.zeros_like(y_lead)
    for result in rhythm:
        group = np.zeros_like(y_lead)
        for i in result["track_indices"]:
            t = score.tracks[i]
            audio = synthesize_track(t, total_sec, sr, score.grid.bars)
            group += audio
            if t.role == "lead_guitar":
                y_lead += audio
                y_guitars += audio * 0.95
            elif t.role == "rhythm_guitar":
                y_guitars += audio * 0.70
            else:
                wt = 0.75 if t.role == "bass" else (0.65 if t.is_percussion else 0.55)
                y_full += audio * wt
        _rhythm_clip(result, score, work, out, group, sr, explicit_range)
    if np.max(np.abs(y_lead)) > 0.92:
        y_lead *= 0.92 / float(np.max(np.abs(y_lead)))
    if np.max(np.abs(y_guitars)) > 0.92:
        y_guitars *= 0.92 / float(np.max(np.abs(y_guitars)))

    y_full += y_guitars
    if np.max(np.abs(y_full)) > 0.92:
        y_full *= 0.92 / float(np.max(np.abs(y_full)))

    p_lead = out / "synth_lead.wav"
    p_guitars = out / "synth_guitars.wav"
    p_full = out / "synth_full.wav"
    sf.write(str(p_lead), y_lead, sr)
    sf.write(str(p_guitars), y_guitars, sr)
    sf.write(str(p_full), y_full, sr)

    # 2. Load dynamically bound Lead channel stem + full guitar stem for residual comparison
    stems_dir = work / "stems"
    pan_dir = work / "pan_stems"
    guitar_wav = stems_dir / "guitar.wav"
    eff_ch = resolve_lead_channel(
        explicit=lead_channel if lead_channel != "auto" else score.lead_channel,
        manifest_path=work / "microscope_manifest.json",
    )
    ch_file_map = {
        "center": pan_dir / "guitar_center.wav",
        "hard_l": pan_dir / "guitar_hard_L.wav",
        "hard_r": pan_dir / "guitar_hard_R.wav",
        "mixed": guitar_wav,
    }
    lead_ref_wav = ch_file_map.get(eff_ch, pan_dir / "guitar_center.wav")
    if not lead_ref_wav.exists() and (pan_dir / "guitar_center.wav").exists():
        lead_ref_wav = pan_dir / "guitar_center.wav"

    bar_lead_stats: list[dict] = []
    bar_guitar_stats: list[dict] = []
    orig_lead_ref: np.ndarray | None = None
    orig_guitar_ref: np.ndarray | None = None

    if lead_ref_wav.exists() and any(t.role == "lead_guitar" for t in score.tracks):
        yc, src = sf.read(str(lead_ref_wav), always_2d=True)
        orig_lead_ref = librosa.resample(np.mean(yc, axis=1).astype(np.float32), orig_sr=src, target_sr=sr) if src != sr else np.mean(yc, axis=1).astype(np.float32)
        bar_lead_stats = _bar_cqt_similarity(orig_lead_ref, y_lead, sr, score, fmin_midi=40, fmax_midi=76)

    if guitar_wav.exists() and any(t.role.endswith("_guitar") for t in score.tracks):
        yg, srg = sf.read(str(guitar_wav), always_2d=True)
        orig_guitar_ref = librosa.resample(np.mean(yg, axis=1).astype(np.float32), orig_sr=srg, target_sr=sr) if srg != sr else np.mean(yg, axis=1).astype(np.float32)
        bar_guitar_stats = _bar_cqt_similarity(orig_guitar_ref, y_guitars, sr, score, fmin_midi=40, fmax_midi=76)

    # 3. Rank Top-K highest-residual active windows (skip silent/fadeout bars where orig_energy is tiny)
    active_stats = bar_lead_stats or bar_guitar_stats
    top_windows: list[dict] = []
    if active_stats:
        energies = [b["orig_energy"] for b in active_stats]
        e_thresh = max(0.05, float(np.percentile(energies, 20)))
        win_candidates = []
        n_bars = len(active_stats)
        for i in range(0, n_bars, window_bars):
            chunk = active_stats[i : min(n_bars, i + window_bars)]
            mean_e = float(np.mean([c["orig_energy"] for c in chunk]))
            if mean_e < e_thresh:
                continue
            mean_cos = float(np.mean([c["cosine"] for c in chunk]))
            win_candidates.append({
                "bar_start": chunk[0]["bar"],
                "bar_end": chunk[-1]["bar"],
                "start_sec": chunk[0]["start_sec"],
                "end_sec": chunk[-1]["end_sec"],
                "mean_cosine": round(mean_cos, 4),
                "mean_residual": round(1.0 - mean_cos, 4),
            })
        win_candidates.sort(key=lambda x: x["mean_residual"], reverse=True)
        top_windows = win_candidates[:top_k_windows]

    if explicit_range:
        b0, b1 = max(1, explicit_range[0]), min(len(score.grid.bars), explicit_range[1])
        top_windows.insert(0, {
            "bar_start": b0,
            "bar_end": b1,
            "start_sec": score.grid.bars[b0 - 1].start_sec,
            "end_sec": score.grid.bars[b1 - 1].end_sec,
            "mean_cosine": 0.0,
            "mean_residual": 0.0,
            "explicit": True,
        })

    # 4. Export Stereo A/B (L=Original, R=Synth) & Sequential Orig->Synth clips for Top-K windows
    ref_audio = orig_lead_ref if orig_lead_ref is not None else orig_guitar_ref
    syn_audio = y_lead if orig_lead_ref is not None else y_guitars
    ab_clips: list[dict] = []
    if ref_audio is not None:
        for w in top_windows:
            s0 = max(0, int(w["start_sec"] * sr))
            s1 = min(min(len(ref_audio), len(syn_audio)), int(w["end_sec"] * sr))
            if s1 - s0 < sr // 2:
                continue
            seg_o = ref_audio[s0:s1].copy()
            seg_s = syn_audio[s0:s1].copy()
            # Peak-match both channels to -2 dB for effortless A/B listening
            if np.max(np.abs(seg_o)) > 1e-4:
                seg_o *= 0.80 / float(np.max(np.abs(seg_o)))
            if np.max(np.abs(seg_s)) > 1e-4:
                seg_s *= 0.80 / float(np.max(np.abs(seg_s)))

            tag = f"B{w['bar_start']:03d}_{w['bar_end']:03d}"
            ab_wav = out / f"ab_Lorig_Rsynth_{tag}.wav"
            sf.write(str(ab_wav), np.stack([seg_o, seg_s], axis=1), sr)
            ab_mp3 = _try_export_mp3(ab_wav, out / f"ab_Lorig_Rsynth_{tag}.mp3")

            # Sequential clip (Original -> 0.4s silence -> Synth) ideal for multimodal audio LLM critique!
            gap = np.zeros(int(0.4 * sr), dtype=np.float32)
            seq_wav = out / f"seq_orig_then_synth_{tag}.wav"
            sf.write(str(seq_wav), np.concatenate([seg_o, gap, seg_s]), sr)
            seq_mp3 = _try_export_mp3(seq_wav, out / f"seq_orig_then_synth_{tag}.mp3")

            ab_clips.append({
                "bars": tag,
                "mean_residual": w["mean_residual"],
                "ab_stereo": str(ab_mp3 or ab_wav),
                "sequential_for_llm": str(seq_mp3 or seq_wav),
            })

    # 5. Plot Residual Overview PNG
    overview_png = None
    if bar_lead_stats or bar_guitar_stats:
        fig, ax = plt.subplots(1, 1, figsize=(16, 4.5))
        if bar_lead_stats:
            bx = [x["bar"] for x in bar_lead_stats]
            by = [x["cosine"] * 100.0 for x in bar_lead_stats]
            ax.plot(bx, by, label="Lead Synth vs Center Stem (Exact-Pitch CQT %)", color="cyan", linewidth=1.8)
        if bar_guitar_stats:
            bx = [x["bar"] for x in bar_guitar_stats]
            by = [x["cosine"] * 100.0 for x in bar_guitar_stats]
            ax.plot(bx, by, label="Lead+Rhythm Synth vs Guitar Stem (Exact-Pitch CQT %)", color="orange", linewidth=1.5, alpha=0.85)
        for w in top_windows:
            if not w.get("explicit"):
                ax.axvspan(w["bar_start"] - 0.5, w["bar_end"] + 0.5, color="red", alpha=0.16)
        ax.set_facecolor("#111318")
        fig.patch.set_facecolor("#111318")
        ax.tick_params(colors="white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")
        ax.set_ylim(0, 100)
        ax.set_xlabel("Bar Number")
        ax.set_ylabel("Exact-Pitch CQT Alignment (%)")
        ax.set_title("Audition Residual Overview (Red Bands = Top Mismatch Windows to Review)")
        ax.grid(alpha=0.2, color="white")
        ax.legend(facecolor="#1b1f27", edgecolor="gray", labelcolor="white")
        fig.tight_layout()
        overview_png = str(out / "residual_overview.png")
        fig.savefig(overview_png, dpi=150)
        plt.close(fig)

    mean_lead_cos = round(float(np.mean([b["cosine"] for b in bar_lead_stats])) * 100.0, 1) if bar_lead_stats else None
    mean_guitar_cos = round(float(np.mean([b["cosine"] for b in bar_guitar_stats])) * 100.0, 1) if bar_guitar_stats else None

    bar_diagnostics = {}
    global_slot_metrics = None
    if ref_audio is not None:
        # Use subtracted pure-lead CQT when all 3 pan stems exist so rhythm bleed never inflates missing_rate!
        pure_cqt_ov = None
        pL, pC, pR = pan_dir / "guitar_hard_L.wav", pan_dir / "guitar_center.wav", pan_dir / "guitar_hard_R.wav"
        if orig_lead_ref is not None and eff_ch in ("center", "hard_l", "hard_r") and pL.exists() and pC.exists() and pR.exists():
            def _load_rs(p: Path) -> np.ndarray:
                a, s = sf.read(str(p), always_2d=True)
                m = np.mean(a, axis=1).astype(np.float32)
                return librosa.resample(m, orig_sr=s, target_sr=sr) if s != sr else m
            cL = _cqt_semitone_36bpo(_load_rs(pL), sr, 40, 37, 256)
            cC = _cqt_semitone_36bpo(_load_rs(pC), sr, 40, 37, 256)
            cR = _cqt_semitone_36bpo(_load_rs(pR), sr, 40, 37, 256)
            nf = min(cL.shape[1], cC.shape[1], cR.shape[1])
            cL, cC, cR = cL[:, :nf], cC[:, :nf], cR[:, :nf]
            if eff_ch == "hard_l":
                pure_cqt_ov = np.maximum(0.0, cL - 0.45 * (0.5 * (cC + cR)))
            elif eff_ch == "hard_r":
                pure_cqt_ov = np.maximum(0.0, cR - 0.45 * (0.5 * (cC + cL)))
            else:
                pure_cqt_ov = np.maximum(0.0, cC - 0.45 * (0.5 * (cL + cR)))

        global_slot_metrics = _compute_global_slot_metrics(ref_audio, syn_audio, sr, score, orig_cqt_override=pure_cqt_ov)
        if top_windows:
            bar_diagnostics = _compute_window_diagnostics(ref_audio, syn_audio, sr, score, top_windows)

    report = {
        "rhythm_audit": rhythm,
        "lead_channel": eff_ch,
        "synth_files": {
            "lead": str(p_lead),
            "guitars": str(p_guitars),
            "full_band": str(p_full),
        },
        "mean_lead_exact_cqt_pct": mean_lead_cos,
        "mean_guitars_exact_cqt_pct": mean_guitar_cos,
        "global_slot_metrics": global_slot_metrics,
        "top_mismatch_windows": top_windows,
        "bar_diagnostics": bar_diagnostics,
        "ab_clips": ab_clips,
        "residual_overview_png": overview_png,
    }
    (out / "audition_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
