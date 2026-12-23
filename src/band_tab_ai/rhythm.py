"""Pitch-independent attack and sustain checks against separated instrument stems."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import ndimage, signal

from .gp_writer import TICKS_PER_BEAT
from .schema import BandScore, BarMeta, NoteEvent, TrackScore


_STEMS = {"bass": "bass", "drums": "drums", "vocal": "vocals", "keyboard": "piano"}
_PANS = {"hard_l": "guitar_hard_L", "hard_r": "guitar_hard_R", "center": "guitar_center"}


def _written_time(note: NoteEvent, grids: dict[int, np.ndarray]) -> NoteEvent:
    """Follow GP beat positions even if the draft retains pre-quantization timestamps."""
    if note.bar not in grids or note.beat_pos is None:
        return note
    edges = grids[note.bar]
    ticks = np.arange(len(edges)) * (TICKS_PER_BEAT / 4)
    tick = round(note.beat_pos * TICKS_PER_BEAT)
    start = float(np.interp(tick, ticks, edges))
    tie = note.tie_to_next
    if note.duration_beats is None:
        end = start + (note.end_sec - note.start_sec)
    else:
        end_tick = tick + round(note.duration_beats * TICKS_PER_BEAT)
        end = float(np.interp(end_tick, ticks, edges))
        tie = tie or end_tick > ticks[-1]
    return note.model_copy(update={"start_sec": start, "end_sec": end, "tie_to_next": bool(tie)})


def sounding_notes(track: TrackScore, bars: list[BarMeta] | None = None) -> list[NoteEvent]:
    """Coalesce explicit ties, including ties on just one string of a chord."""
    grids = {b.bar_num: _grid(b) for b in bars or []}
    written = (_written_time(n, grids) for n in track.notes)
    notes: list[NoteEvent] = []
    pending = {}
    for note in sorted(written, key=lambda n: (n.start_sec, n.pitch)):
        key = (note.string, note.pitch)
        i = pending.pop(key, None)
        if i is not None and abs(notes[i].end_sec - note.start_sec) < 0.001:
            notes[i] = notes[i].model_copy(update={"end_sec": note.end_sec, "tie_to_next": note.tie_to_next})
        else:
            i = len(notes)
            notes.append(note)
        if note.tie_to_next:
            pending[key] = i
    return notes


def stem_groups(score: BandScore, work: Path, channel: str = "auto") -> dict[Path | None, list[int]]:
    """Compare the union of attacks if several parts share one reference."""
    groups = defaultdict(list)
    if channel == "auto":
        channel = score.lead_channel
    paths = {}
    for i, track in enumerate(score.tracks):
        if track.role.endswith("_guitar"):
            pan = "hard_l" if track.pan < 8 else "hard_r" if track.pan > 8 else "center"
            if track.role == "lead_guitar" and channel in _PANS:
                pan = channel
            split = work / "pan_stems" / (_PANS[pan] + ".wav")
            if not split.is_file() and pan != "center":
                split = work / "stems" / ("guitar_left.wav" if pan == "hard_l" else "guitar_right.wav")
            paths[i] = split
        else:
            path = work / "stems" / (_STEMS[track.role] + ".wav")
            groups[path if path.is_file() else None].append(i)

    # A full guitar stem cannot be used to judge just one of several guitarists.
    mixed = work / "stems" / "guitar.wav"
    same_pan = len(set(paths.values())) == 1 and channel not in _PANS
    if mixed.is_file() and (same_pan or not all(p.is_file() for p in paths.values())):
        paths = dict.fromkeys(paths, mixed)
    for i, path in paths.items():
        groups[path if path.is_file() else None].append(i)
    return dict(groups)


def _envelopes(path: Path) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Positive spectral flux (attacks) and RMS (activity), sampled every ~4 ms."""
    flux, levels = [], []
    with sf.SoundFile(path) as audio:
        sr = audio.samplerate
        duration = len(audio) / sr
        hop = max(1, round(sr * 0.004))
        width = 8 * hop
        # Bound memory on long recordings. Read two preceding frames for the
        # difference across block boundaries, including silence before time zero.
        for first in range(0, len(audio), 2048 * hop):
            count = min(2048, (len(audio) - first + hop - 1) // hop)
            start = first - 6 * hop
            audio.seek(max(0, start))
            length = (count + 9) * hop
            x = audio.read(length + min(0, start), dtype="float32", always_2d=True, fill_value=0)
            mono = np.pad(x.mean(axis=1), (max(0, -start), 0))
            frames = np.lib.stride_tricks.sliding_window_view(mono, width)[::hop]
            levels.append(np.sqrt(np.mean(frames[2:] ** 2, axis=1)))
            freq, _, spec = signal.stft(mono, sr, nperseg=width, noverlap=width - hop, boundary=None)
            # Pick transients reveal repeated bass notes even when the fundamental holds.
            log_mag = np.log1p(1000 * np.abs(spec[freq <= 6000]))
            flux.append(np.maximum(0, log_mag[:, 2:] - log_mag[:, :-2]).sum(axis=0))
    if not flux:
        return np.array([]), np.array([]), hop / sr, duration
    return np.concatenate(flux), np.concatenate(levels), hop / sr, duration


def _grid(bar: BarMeta) -> np.ndarray:
    """Sixteenth boundaries, interpolated from recorded beat times when available."""
    n = bar.time_sig_num
    beats = np.array([*bar.beat_times, bar.end_sec])
    if len(beats) != n + 1 or not np.all(np.diff(beats) > 0) or abs(beats[0] - bar.start_sec) > 0.001:
        beats = np.linspace(bar.start_sec, bar.end_sec, n + 1)
    slots = max(1, round(16 * n / bar.time_sig_den))
    return np.interp(np.linspace(0, n, slots + 1), np.arange(n + 1), beats)


def stem_timing(path: Path, bars: list[BarMeta]) -> list[dict]:
    """Return unquantized attack times and one-based sounding sixteenths per bar."""
    flux, rms, step, duration = _envelopes(path)
    if not len(rms):
        return []
    flux = ndimage.gaussian_filter1d(flux, 1)
    floor = max(1e-5, float(np.percentile(rms, 95)) * 0.07)
    # A local threshold keeps loud choruses from masking quieter verses.
    peak = ndimage.maximum_filter1d(flux, size=round(1.5 / step))
    baseline = ndimage.median_filter(flux, size=round(0.10 / step))
    fastest = min((np.min(np.diff(_grid(b))) for b in bars), default=0.125)
    # A sharp release also spreads energy into new frequency bins. Reject
    # collapses in level before peak suppression can hide the next attack.
    before = np.pad(rms, (5, 0))[:-5]
    after = np.pad(rms, (0, 6))[6:]
    candidate = (rms >= floor) & (after >= before * 0.4)
    prominence = np.maximum(peak * 0.045, baseline * 0.85)
    indices, _ = signal.find_peaks(
        np.pad(flux, 1), distance=max(1, round(min(0.06, 0.6 * fastest) / step)),
        height=np.pad(np.where(candidate, 0.0, np.inf), 1),
        prominence=np.pad(np.maximum(prominence, 1.0), 1),
    )
    indices -= 1
    times = (indices * step).round(5)
    result = []
    for i, bar in enumerate(bars):
        edges = _grid(bar)
        mid = (edges[:-1] + edges[1:]) / 2
        samples = np.rint(mid / step).astype(int)
        valid = (mid >= 0) & (mid < duration)
        active = valid & (rms[samples.clip(0, len(rms) - 1)] >= floor)
        # Keep a slightly early downbeat in the bar it anticipates.
        begin = edges[0] - min(0.05, (edges[1] - edges[0]) / 2)
        end = bar.end_sec
        if i + 1 < len(bars) and abs(bars[i + 1].start_sec - end) < 0.001:
            following = _grid(bars[i + 1])
            end = following[0] - min(0.05, (following[1] - following[0]) / 2)
        lo, hi = np.searchsorted(times, (begin, end))
        result.append({
            "bar": bar.bar_num,
            "attacks_sec": times[lo:hi].tolist(),
            "sounding": (np.flatnonzero(active) + 1).tolist(),
            "covered": int(valid.sum()),
            "through_sec": min(duration, bar.end_sec),
        })
    return result


def rhythm_reference(work: Path, bars: list[BarMeta]) -> dict:
    stems = [*_STEMS.values(), "guitar", "guitar_left", "guitar_right"]
    paths = [work / "stems" / f"{stem}.wav" for stem in stems]
    paths.extend(work / "pan_stems" / f"{stem}.wav" for stem in _PANS.values())
    return {p.relative_to(work).as_posix(): stem_timing(p, bars) for p in paths if p.is_file()}


def _match(attacks: list[float], expected: list[float], tolerance: float) -> tuple[list[float], list[float]]:
    """Match sorted times one-to-one. A nearby stroke cannot cover two attacks."""
    missing, extra = [], []
    i = j = 0
    while i < len(attacks) and j < len(expected):
        delta = attacks[i] - expected[j]
        if delta < -tolerance:
            missing.append(attacks[i])
            i += 1
        elif delta > tolerance:
            extra.append(expected[j])
            j += 1
        else:
            i += 1
            j += 1
    return missing + attacks[i:], extra + expected[j:]


def _sixteenths(times: list[float], edges: np.ndarray) -> np.ndarray:
    """Fractional sixteenth positions for grouping repeats. Keep raw times for matching."""
    return np.interp(times, edges, np.arange(len(edges))) + 1


def compare_rhythm(bars: list[BarMeta], timing: list[dict], tracks: list[TrackScore]) -> dict:
    """Compare every occurrence, independent of pitch, top-k ranking or other instruments."""
    notes = sorted((n for t in tracks for n in sounding_notes(t, bars)), key=lambda n: n.start_sec)
    starts = np.array([n.start_sec for n in notes])
    ends = np.maximum.accumulate([n.end_sec for n in notes])
    differences = []
    repeats = defaultdict(list)
    detected = written = matched = 0
    for bar, ref in zip(bars, timing):
        if not ref["covered"]:
            continue
        edges = _grid(bar)
        mid = (edges[:-1] + edges[1:]) / 2
        tolerance = min(0.05, float(np.min(np.diff(edges))) * 0.48)
        lo, hi = np.searchsorted(starts, (max(0, bar.start_sec - 0.0001), ref["through_sec"] - 0.0001))
        expected = sorted(set(starts[lo:hi].round(5).tolist()))
        attacks = ref["attacks_sec"]
        missing, extra = _match(attacks, expected, tolerance)
        detected += len(attacks)
        written += len(expected)
        matched += len(expected) - len(extra)
        if expected and (missing or extra):
            # Preserve tuplets and faster subdivisions in the written pattern.
            pattern = tuple(_sixteenths(expected, edges).round(3).tolist())
            for kind, times in (("missing", missing), ("extra", extra)):
                for slot in set(np.rint(_sixteenths(times, edges)).astype(int).tolist()):
                    if slot <= len(mid):
                        repeats[(len(mid), pattern, kind, slot)].append(bar.bar_num)

        short, long = [], []
        if not tracks[0].is_percussion:
            # Compare the union of sounding intervals, including cross-bar ties.
            # Drum hit lengths denote notation values rather than sample decays.
            slots = mid[(mid >= 0) & (mid < ref["through_sec"])]
            active = np.searchsorted(ends, slots, side="right") < np.searchsorted(starts, slots, side="right")
            actual = set(ref["sounding"])
            scored = set((np.searchsorted(mid, slots[active]) + 1).tolist())
            short = sorted(actual - scored)
            long = sorted(scored - actual)
        if missing or extra or short or long:
            first = min(missing + extra) if missing or extra else mid[min(short + long) - 1]
            beat = 1 + np.interp(first, edges, np.arange(len(edges))) / 4
            differences.append({
                "bar": bar.bar_num, "start_sec": bar.start_sec,
                "review_beat": round(float(beat), 2),
                "missing_in_score_sec": missing, "extra_in_score_sec": extra,
                "missing_activity": short, "extra_activity": long,
            })
    # A repeated placement error can hide behind a good whole-song F1.
    recurring = [
        {"written_sixteenths": list(pattern), "kind": kind, "sixteenth": slot, "bars": occurrences}
        for (_, pattern, kind, slot), occurrences in repeats.items() if len(occurrences) >= 3
    ]
    recurring.sort(key=lambda r: len(r["bars"]), reverse=True)
    return {
        "detected_attacks": detected, "score_attacks": written, "matched_attacks": matched,
        "onset_f1_pct": round(200 * matched / (detected + written), 1) if detected + written else None,
        "bars_checked": sum(bool(r["covered"]) for r in timing),
        "recurring": recurring,
        "differences": differences,
    }


def review_location(result: dict) -> tuple[int, float]:
    """Prioritize recurring issues, then attack count and sustain discrepancies."""
    if result["recurring"]:
        issue = result["recurring"][0]
        return issue["bars"][0], 1 + (issue["sixteenth"] - 1) / 4
    worst = max(result["differences"], key=lambda d: (
        len(d["missing_in_score_sec"]) + len(d["extra_in_score_sec"]),
        len(d["missing_activity"]) + len(d["extra_activity"]),
    ))
    return worst["bar"], worst["review_beat"]


def audit_rhythm(score: BandScore, work: Path, channel: str = "auto") -> list[dict]:
    results = []
    for path, indices in stem_groups(score, work, channel).items():
        tracks = [score.tracks[i] for i in indices]
        names = [t.name for t in tracks]
        if path is None:
            for i, name in zip(indices, names):
                results.append({"tracks": [name], "track_indices": [i], "stem": None, "skipped": "missing stem"})
            continue
        result = compare_rhythm(score.grid.bars, stem_timing(path, score.grid.bars), tracks)
        results.append({"tracks": names, "track_indices": indices, "stem": path.relative_to(work).as_posix(), **result})
    return results
