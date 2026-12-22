"""
Universal External Score Importer (`band-tab-ai import`):
Imports scores produced by ANY external AI model (e.g., frontier multimodal models like Astra,
DAWs, or community tabs) in `.mid/.midi`, `.musicxml/.mxl/.xml`, `.gp5/.gp4/.gp3`, or `.gp`
into a structured `BandScore` JSON — ready for:
- `band-tab-ai fingering` (Zero-Drop 648mm biomechanical 4-finger & ms-shift solver)
- `band-tab-ai articulate` (acoustic bend/slide/H-P/palm-mute refinement against isolated stems)
- `band-tab-ai audit` & `gate` (J-Rock harmony whitelist, ghost check & hard quality gate)
- `band-tab-ai compile` (native UTF-8 Guitar Pro 7/8 `.gp` output with zero CJK garbling)
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Literal

import numpy as np

from .schema import (
    BandScore,
    BarMeta,
    BeatGrid,
    NoteEvent,
    STANDARD_BASS_TUNING,
    STANDARD_GUITAR_TUNING,
    TrackScore,
)

_STEP_TO_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _infer_track_role(
    name: str,
    program: int,
    is_drum: bool,
    median_pitch: float,
    existing_guitar_roles: set[str],
) -> Literal["lead_guitar", "rhythm_guitar", "bass", "drums", "keyboard"]:
    if is_drum:
        return "drums"
    low = name.lower()
    if any(k in low for k in ("drum", "perc", "kit", "鼓")):
        return "drums"
    if any(k in low for k in ("bass", "贝斯")) or (32 <= program <= 39):
        return "bass"
    if any(k in low for k in ("piano", "key", "synth", "pad", "organ", "string", "键盘", "钢琴", "合成")):
        return "keyboard"
    if any(k in low for k in ("lead", "solo", "主音")):
        return "lead_guitar"
    if any(k in low for k in ("rhythm", "chord", "backing", "节奏")):
        return "rhythm_guitar"
    if 24 <= program <= 31:
        if "lead_guitar" not in existing_guitar_roles and median_pitch >= 56.0:
            return "lead_guitar"
        if "rhythm_guitar" not in existing_guitar_roles:
            return "rhythm_guitar"
        return "lead_guitar"
    if program in range(0, 24) or program >= 40:
        return "keyboard"
    if median_pitch < 46.0:
        return "bass"
    return "lead_guitar" if "lead_guitar" not in existing_guitar_roles else "rhythm_guitar"


def _build_uniform_grid(
    bpm: float,
    total_sec: float,
    ts_num: int = 4,
    ts_den: int = 4,
    bar_signatures: dict[int, tuple[int, int, float]] | None = None,
    tracker_backend: str = "imported",
) -> BeatGrid:
    bpm = max(40.0, min(300.0, float(bpm)))
    bar_signatures = bar_signatures or {}
    bars: list[BarMeta] = []
    cur_t = 0.0
    bar_num = 1
    max_bars = max(1, min(600, int(np.ceil(total_sec / max(0.5, (ts_num * (4.0 / ts_den)) * (60.0 / bpm)))) + 1))

    # GP and MusicXML supply every measure. Only MIDI needs a time-based cutoff.
    while bar_num <= len(bar_signatures) or (not bar_signatures and cur_t < total_sec + 0.01):
        if bar_num > max_bars and bar_num > len(bar_signatures):
            break
        n_num, n_den, b_bpm = bar_signatures.get(bar_num, (ts_num, ts_den, bpm))
        q_beats = n_num * (4.0 / n_den)
        dur = q_beats * (60.0 / max(40.0, b_bpm))
        bt = [round(cur_t + k * (dur / max(1, n_num)), 4) for k in range(n_num)]
        bars.append(
            BarMeta(
                bar_num=bar_num,
                start_sec=round(cur_t, 4),
                end_sec=round(cur_t + dur, 4),
                time_sig_num=n_num,
                time_sig_den=n_den,
                bpm=round(b_bpm, 2),
                beat_times=bt,
            )
        )
        cur_t += dur
        bar_num += 1
        if bar_num > 600:
            break

    if not bars:
        dur = ts_num * (4.0 / ts_den) * (60.0 / bpm)
        bars = [
            BarMeta(
                bar_num=1,
                start_sec=0.0,
                end_sec=round(dur, 4),
                time_sig_num=ts_num,
                time_sig_den=ts_den,
                bpm=round(bpm, 2),
                beat_times=[round(k * (dur / ts_num), 4) for k in range(ts_num)],
            )
        ]

    return BeatGrid(
        bpm=round(bpm, 2),
        time_signature_num=ts_num,
        time_signature_den=ts_den,
        downbeat_times=[b.start_sec for b in bars],
        beat_times=[t for b in bars for t in b.beat_times],
        first_downbeat_sec=0.0,
        total_bars=len(bars),
        bar_duration_sec=round(bars[0].end_sec - bars[0].start_sec, 4),
        bars=bars,
        tracker_backend=tracker_backend,
    )


def _assign_bar_and_beat(ev_start: float, ev_end: float, grid: BeatGrid) -> tuple[int, float, float]:
    """Map continuous seconds onto (bar_num, beat_pos_quantized_24t, duration_beats)."""
    for bm in grid.bars:
        if bm.start_sec - 0.03 <= ev_start < bm.end_sec - 0.01:
            q_beats = bm.time_sig_num * (4.0 / bm.time_sig_den)
            bar_dur = max(0.1, bm.end_sec - bm.start_sec)
            rel_beats = ((ev_start - bm.start_sec) / bar_dur) * q_beats
            # Snap to 24 ticks/quarter (handles 16th, 32nd & triplets cleanly!)
            b_q = max(0.0, round(rel_beats * 24.0) / 24.0)
            if b_q >= q_beats - 1e-4:
                if bm.bar_num < len(grid.bars):
                    next_bm = grid.bars[bm.bar_num]
                    dur_b = max(0.125, round(((ev_end - ev_start) / max(0.1, next_bm.end_sec - next_bm.start_sec)) * q_beats * 24.0) / 24.0)
                    return next_bm.bar_num, 0.0, dur_b
                b_q = max(0.0, q_beats - 0.25)
            dur_b = max(0.125, round(((ev_end - ev_start) / bar_dur) * q_beats * 24.0) / 24.0)
            return bm.bar_num, round(b_q, 4), round(dur_b, 4)

    last = grid.bars[-1]
    return last.bar_num, 0.0, 0.5


def import_midi(midi_path: str | Path) -> BandScore:
    """Import a multi-track Standard MIDI File (.mid/.midi) into BandScore."""
    import pretty_midi

    p = Path(midi_path).resolve()
    pm = pretty_midi.PrettyMIDI(str(p))

    tempo_times, tempos = pm.get_tempo_changes()
    bpm = float(tempos[0]) if len(tempos) else 120.0
    ts_num = int(pm.time_signature_changes[0].numerator) if pm.time_signature_changes else 4
    ts_den = int(pm.time_signature_changes[0].denominator) if pm.time_signature_changes else 4
    total_sec = max(pm.get_end_time(), 2.0)

    grid = _build_uniform_grid(bpm=bpm, total_sec=total_sec, ts_num=ts_num, ts_den=ts_den, tracker_backend="imported_midi")
    tracks: list[TrackScore] = []
    seen_guitar_roles: set[str] = set()

    for idx, inst in enumerate(pm.instruments):
        if not inst.notes:
            continue
        med_pitch = float(np.median([n.pitch for n in inst.notes]))
        t_name = (inst.name or "").strip() or f"Track {idx + 1}"
        role = _infer_track_role(t_name, int(inst.program), bool(inst.is_drum), med_pitch, seen_guitar_roles)
        if role in ("lead_guitar", "rhythm_guitar"):
            seen_guitar_roles.add(role)

        notes: list[NoteEvent] = []
        for n in sorted(inst.notes, key=lambda x: (x.start, x.pitch)):
            bar_num, beat_pos, dur_b = _assign_bar_and_beat(float(n.start), float(n.end), grid)
            notes.append(
                NoteEvent(
                    start_sec=round(float(n.start), 4),
                    end_sec=round(float(n.end), 4),
                    pitch=int(n.pitch),
                    velocity=max(20, min(127, int(n.velocity))),
                    bar=bar_num,
                    beat_pos=beat_pos,
                    duration_beats=dur_b,
                )
            )

        tuning = (
            []
            if (role in ("drums", "keyboard"))
            else (list(STANDARD_BASS_TUNING) if role == "bass" else list(STANDARD_GUITAR_TUNING))
        )
        prog = 0 if role == "drums" else (int(inst.program) if inst.program else (29 if role == "lead_guitar" else (30 if role == "rhythm_guitar" else 33)))
        tracks.append(
            TrackScore(
                name=t_name,
                role=role,
                midi_program=prog,
                is_percussion=(role == "drums"),
                tuning=tuning,
                notes=notes,
            )
        )

    return BandScore(
        title=p.stem,
        artist="Imported",
        source_audio=str(p),
        grid=grid,
        tracks=tracks,
    )


def import_musicxml(xml_path: str | Path) -> BandScore:
    """Import uncompressed (.musicxml/.xml) or compressed (.mxl) MusicXML into BandScore."""
    p = Path(xml_path).resolve()
    if p.suffix.lower() == ".mxl":
        with zipfile.ZipFile(p, "r") as zf:
            xml_names = [n for n in zf.namelist() if n.endswith(".xml") and not n.startswith("META-INF/")]
            if not xml_names:
                raise ValueError(f"No MusicXML payload found inside {p}")
            root = ET.fromstring(zf.read(xml_names[0]))
    else:
        root = ET.fromstring(p.read_bytes())

    # Strip namespace prefixes if present
    for el in root.iter():
        if "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]

    part_names: dict[str, str] = {}
    part_progs: dict[str, int] = {}
    for sp in root.findall(".//part-list/score-part"):
        pid = sp.attrib.get("id", "")
        pname = (sp.findtext("part-name") or "").strip() or pid or "Part"
        part_names[pid] = pname
        mp = sp.findtext(".//midi-instrument/midi-program")
        part_progs[pid] = max(0, int(mp) - 1) if mp and mp.isdigit() else 29

    # First pass: inspect BPM, bar signatures & measure count from first part
    parts = root.findall("part")
    if not parts:
        raise ValueError(f"No <part> elements found in {p}")

    bpm = 120.0
    ts_num, ts_den = 4, 4
    bar_sigs: dict[int, tuple[int, int, float]] = {}

    for m_idx, meas in enumerate(parts[0].findall("measure"), start=1):
        snd = meas.find(".//sound[@tempo]")
        if snd is not None:
            try:
                bpm = float(snd.attrib["tempo"])
            except ValueError:
                pass
        pm_el = meas.find(".//metronome/per-minute")
        if pm_el is not None and pm_el.text:
            try:
                bpm = float(pm_el.text.strip())
            except ValueError:
                pass
        beats_el = meas.find(".//attributes/time/beats")
        btype_el = meas.find(".//attributes/time/beat-type")
        if beats_el is not None and btype_el is not None and beats_el.text and btype_el.text:
            try:
                ts_num, ts_den = int(beats_el.text), int(btype_el.text)
            except ValueError:
                pass
        bar_sigs[m_idx] = (ts_num, ts_den, bpm)

    n_meas = max(1, len(bar_sigs))
    est_sec = sum((n * (4.0 / d)) * (60.0 / max(40.0, b)) for n, d, b in bar_sigs.values())
    grid = _build_uniform_grid(
        bpm=bar_sigs.get(1, (4, 4, 120.0))[2],
        total_sec=est_sec,
        ts_num=bar_sigs.get(1, (4, 4, 120.0))[0],
        ts_den=bar_sigs.get(1, (4, 4, 120.0))[1],
        bar_signatures=bar_sigs,
        tracker_backend="imported_musicxml",
    )

    tracks: list[TrackScore] = []
    seen_guitar_roles: set[str] = set()

    for p_el in parts:
        pid = p_el.attrib.get("id", "P1")
        t_name = part_names.get(pid, pid)
        prog = part_progs.get(pid, 29)
        divisions = 1
        raw_notes: list[NoteEvent] = []
        is_drum = False

        for m_idx, meas in enumerate(p_el.findall("measure"), start=1):
            if m_idx > len(grid.bars):
                break
            bm = grid.bars[m_idx - 1]
            div_el = meas.find("attributes/divisions")
            if div_el is not None and div_el.text and div_el.text.isdigit():
                divisions = max(1, int(div_el.text))

            cursor_beats = 0.0
            last_note_start_beat = 0.0
            q_beats = bm.time_sig_num * (4.0 / bm.time_sig_den)
            beat_sec = (bm.end_sec - bm.start_sec) / max(0.25, q_beats)

            for child in meas:
                if child.tag == "backup":
                    dur_v = int(child.findtext("duration") or 0)
                    cursor_beats = max(0.0, cursor_beats - (dur_v / float(divisions)))
                    continue
                if child.tag == "forward":
                    dur_v = int(child.findtext("duration") or 0)
                    cursor_beats += dur_v / float(divisions)
                    continue
                if child.tag != "note":
                    continue

                is_chord = child.find("chord") is not None
                is_rest = child.find("rest") is not None
                dur_v = int(child.findtext("duration") or 0)
                dur_b = max(0.125, dur_v / float(divisions))
                note_beat = last_note_start_beat if is_chord else cursor_beats

                if not is_rest:
                    pitch_el = child.find("pitch")
                    if pitch_el is not None:
                        step = (pitch_el.findtext("step") or "C").strip().upper()
                        alter = int(round(float(pitch_el.findtext("alter") or 0)))
                        octave = int(pitch_el.findtext("octave") or 4)
                        midi_p = max(0, min(127, (octave + 1) * 12 + _STEP_TO_PC.get(step, 0) + alter))
                    else:
                        is_drum = True
                        midi_p = 36

                    # Optional MusicXML technical string/fret
                    str_el = child.find(".//technical/string")
                    fret_el = child.find(".//technical/fret")
                    str_val = int(str_el.text) if (str_el is not None and str_el.text and str_el.text.isdigit()) else None
                    fret_val = int(fret_el.text) if (fret_el is not None and fret_el.text and fret_el.text.isdigit()) else None

                    t0 = round(bm.start_sec + note_beat * beat_sec, 4)
                    t1 = round(t0 + dur_b * beat_sec, 4)
                    raw_notes.append(
                        NoteEvent(
                            start_sec=t0,
                            end_sec=t1,
                            pitch=midi_p,
                            velocity=92,
                            bar=m_idx,
                            beat_pos=round(max(0.0, note_beat), 4),
                            duration_beats=round(dur_b, 4),
                            string=str_val,
                            fret=fret_val,
                        )
                    )

                if not is_chord:
                    last_note_start_beat = cursor_beats
                    cursor_beats += dur_b

        if not raw_notes:
            continue
        med_p = float(np.median([n.pitch for n in raw_notes]))
        role = _infer_track_role(t_name, prog, is_drum, med_p, seen_guitar_roles)
        if role in ("lead_guitar", "rhythm_guitar"):
            seen_guitar_roles.add(role)
        tuning = [] if role in ("drums", "keyboard") else (list(STANDARD_BASS_TUNING) if role == "bass" else list(STANDARD_GUITAR_TUNING))
        tracks.append(
            TrackScore(
                name=t_name,
                role=role,
                midi_program=0 if role == "drums" else prog,
                is_percussion=(role == "drums"),
                tuning=tuning,
                notes=raw_notes,
            )
        )

    title = (root.findtext(".//work/work-title") or root.findtext(".//movement-title") or p.stem).strip()
    return BandScore(title=title, artist="Imported", source_audio=str(p), grid=grid, tracks=tracks)


def import_gp5(gp5_path: str | Path) -> BandScore:
    """Import legacy Guitar Pro 3/4/5 (.gp3/.gp4/.gp5) via PyGuitarPro into UTF-8 BandScore."""
    import guitarpro

    p = Path(gp5_path).resolve()
    # Our GP5 writer uses UTF-8. Older scores often use PyGuitarPro's default CP1252.
    try:
        song = guitarpro.parse(str(p), encoding="utf-8")
    except (UnicodeDecodeError, guitarpro.GPException) as exc:
        # PyGuitarPro wraps decode errors inside tracks and measures.
        if isinstance(exc, guitarpro.GPException) and not isinstance(exc.__cause__, UnicodeDecodeError):
            raise
        song = guitarpro.parse(str(p))
    bpm = float(song.tempo or 120.0)
    bar_sigs: dict[int, tuple[int, int, float]] = {}
    cur_bpm = bpm
    for idx, mh in enumerate(song.measureHeaders, start=1):
        if getattr(mh, "tempo", None) and getattr(mh.tempo, "value", 0):
            cur_bpm = float(mh.tempo.value)
        ts_n = int(mh.timeSignature.numerator)
        ts_d = int(mh.timeSignature.denominator.value)
        bar_sigs[idx] = (ts_n, ts_d, cur_bpm)

    est_sec = sum((n * (4.0 / d)) * (60.0 / max(40.0, b)) for n, d, b in bar_sigs.values())
    grid = _build_uniform_grid(
        bpm=bpm,
        total_sec=est_sec,
        ts_num=bar_sigs.get(1, (4, 4, bpm))[0],
        ts_den=bar_sigs.get(1, (4, 4, bpm))[1],
        bar_signatures=bar_sigs,
        tracker_backend="imported_gp5",
    )

    tracks: list[TrackScore] = []
    seen_guitar_roles: set[str] = set()
    for tr in song.tracks:
        is_drum = bool(tr.isPercussionTrack)
        tuning = [int(s.value) for s in tr.strings] if tr.strings else []
        notes: list[NoteEvent] = []
        for m_idx, meas in enumerate(tr.measures, start=1):
            if m_idx > len(grid.bars):
                break
            bm = grid.bars[m_idx - 1]
            q_beats = bm.time_sig_num * (4.0 / bm.time_sig_den)
            beat_sec = (bm.end_sec - bm.start_sec) / max(0.25, q_beats)
            if not meas.voices:
                continue
            cur_b = 0.0
            for beat in meas.voices[0].beats:
                dur_val = max(1, int(beat.duration.value))
                dur_b = 4.0 / float(dur_val)
                if beat.duration.isDotted:
                    dur_b *= 1.5
                if beat.duration.tuplet and beat.duration.tuplet.enters > 0:
                    dur_b *= float(beat.duration.tuplet.times) / float(beat.duration.tuplet.enters)
                for n in beat.notes:
                    if n.type == guitarpro.NoteType.tie:
                        continue
                    str_num = int(n.string)
                    fret_num = int(n.value)
                    if is_drum:
                        midi_p = fret_num
                    elif 1 <= str_num <= len(tuning):
                        midi_p = tuning[str_num - 1] + fret_num + int(tr.offset or 0)
                    else:
                        midi_p = 60
                    fx = n.effect
                    t0 = round(bm.start_sec + cur_b * beat_sec, 4)
                    t1 = round(t0 + dur_b * beat_sec, 4)
                    notes.append(
                        NoteEvent(
                            start_sec=t0,
                            end_sec=t1,
                            pitch=max(0, min(127, midi_p)),
                            velocity=max(20, min(127, int(n.velocity or 90))),
                            bar=m_idx,
                            beat_pos=round(cur_b, 4),
                            duration_beats=round(dur_b, 4),
                            string=None if is_drum else str_num,
                            fret=None if is_drum else fret_num,
                            palm_mute=bool(fx.palmMute) if fx else False,
                            vibrato=bool(fx.vibrato) if fx else False,
                            hammer_pull=bool(fx.hammer) if fx else False,
                            bend=bool(fx.bend) if fx else False,
                            bend_semitones=1.0 if (fx and fx.bend) else 0.0,
                            slide=bool(fx.slides) if fx else False,
                            slide_type="shift" if (fx and fx.slides) else None,
                            dead_note=(n.type == guitarpro.NoteType.dead),
                        )
                    )
                cur_b += dur_b

        if not notes:
            continue
        med_p = float(np.median([n.pitch for n in notes]))
        prog = int(getattr(tr.channel, "instrument", 29))
        role = _infer_track_role(tr.name or "Track", prog, is_drum, med_p, seen_guitar_roles)
        if role in ("lead_guitar", "rhythm_guitar"):
            seen_guitar_roles.add(role)
        tracks.append(
            TrackScore(
                name=(tr.name or "Track").strip(),
                role=role,
                midi_program=0 if is_drum else prog,
                is_percussion=is_drum,
                tuning=[] if (is_drum or role == "keyboard") else (tuning or (list(STANDARD_BASS_TUNING) if role == "bass" else list(STANDARD_GUITAR_TUNING))),
                capo=int(tr.offset or 0),
                notes=notes,
            )
        )

    return BandScore(
        title=(song.title or p.stem).strip(),
        artist=(song.artist or "Imported").strip(),
        source_audio=str(p),
        grid=grid,
        tracks=tracks,
    )


def import_gp7(gp_path: str | Path) -> BandScore:
    """Import native Guitar Pro 7/8 (.gp GPIF ZIP) into BandScore."""
    p = Path(gp_path).resolve()
    with zipfile.ZipFile(p, "r") as zf:
        root = ET.fromstring(zf.read("Content/score.gpif"))

    title = (root.findtext("./Score/Title") or p.stem).strip()
    artist = (root.findtext("./Score/Artist") or "Imported").strip()

    # Parse Tempo automations
    base_bpm = 120.0
    for auto in root.findall("./MasterTrack/Automations/Automation"):
        if auto.findtext("Type") == "Tempo":
            val_txt = (auto.findtext("Value") or "").strip().split()
            if val_txt:
                try:
                    base_bpm = float(val_txt[0])
                    break
                except ValueError:
                    pass

    # Index Rhythms, Notes, Beats, Voices, Bars
    rhythm_beats: dict[str, float] = {}
    nv_map = {"Whole": 4.0, "Half": 2.0, "Quarter": 1.0, "Eighth": 0.5, "16th": 0.25, "32nd": 0.125, "64th": 0.0625}
    for r_el in root.findall("./Rhythms/Rhythm"):
        rid = r_el.attrib["id"]
        dur = nv_map.get(r_el.findtext("NoteValue") or "Quarter", 1.0)
        if r_el.find("AugmentationDot") is not None:
            dur *= 1.5
        tup = r_el.find("PrimaryTuplet")
        if tup is not None:
            num = int(tup.attrib.get("num", "3"))
            den = int(tup.attrib.get("den", "2"))
            if num > 0:
                dur *= float(den) / float(num)
        rhythm_beats[rid] = dur

    notes_by_id = {n.attrib["id"]: n for n in root.findall("./Notes/Note")}
    beats_by_id = {b.attrib["id"]: b for b in root.findall("./Beats/Beat")}
    voices_by_id = {v.attrib["id"]: v for v in root.findall("./Voices/Voice")}
    bars_by_id = {b.attrib["id"]: b for b in root.findall("./Bars/Bar")}

    master_bars = root.findall("./MasterBars/MasterBar")
    bar_sigs: dict[int, tuple[int, int, float]] = {}
    for m_idx, mb in enumerate(master_bars, start=1):
        t_str = (mb.findtext("Time") or "4/4").strip()
        parts = t_str.split("/")
        ts_n = int(parts[0]) if len(parts) == 2 and parts[0].isdigit() else 4
        ts_d = int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else 4
        bar_sigs[m_idx] = (ts_n, ts_d, base_bpm)

    est_sec = sum((n * (4.0 / d)) * (60.0 / max(40.0, b)) for n, d, b in bar_sigs.values())
    grid = _build_uniform_grid(
        bpm=base_bpm,
        total_sec=est_sec,
        ts_num=bar_sigs.get(1, (4, 4, base_bpm))[0],
        ts_den=bar_sigs.get(1, (4, 4, base_bpm))[1],
        bar_signatures=bar_sigs,
        tracker_backend="imported_gp7",
    )

    gp_tracks = root.findall("./Tracks/Track")
    tracks: list[TrackScore] = []
    seen_guitar_roles: set[str] = set()

    for t_idx, tr_el in enumerate(gp_tracks):
        t_name = (tr_el.findtext("Name") or f"Track {t_idx + 1}").strip()
        inst_type = (tr_el.findtext("./InstrumentSet/Type") or "").strip().lower()
        is_drum = inst_type == "drumkit"
        prog_txt = tr_el.findtext(".//Sounds/Sound/MIDI/Program")
        prog = int(prog_txt) if prog_txt and prog_txt.isdigit() else 29
        capo_txt = tr_el.findtext(".//Staff/Properties/Property[@name='CapoFret']/Fret")
        capo = int(capo_txt) if capo_txt and capo_txt.isdigit() else 0

        # GPIF Tuning/Pitches is LOWEST -> HIGHEST; reverse to GP5 order (HIGHEST -> LOWEST)
        pitches_txt = (tr_el.findtext(".//Staff/Properties/Property[@name='Tuning']/Pitches") or "").strip()
        low_to_high = [int(x) for x in pitches_txt.split() if x.isdigit()]
        tuning = list(reversed(low_to_high)) if (low_to_high and any(v > 0 for v in low_to_high)) else []

        t_notes: list[NoteEvent] = []
        for m_idx, mb in enumerate(master_bars, start=1):
            bm = grid.bars[m_idx - 1]
            q_beats = bm.time_sig_num * (4.0 / bm.time_sig_den)
            beat_sec = (bm.end_sec - bm.start_sec) / max(0.25, q_beats)
            bar_ids = (mb.findtext("Bars") or "").split()
            if t_idx >= len(bar_ids):
                continue
            bar_el = bars_by_id.get(bar_ids[t_idx])
            if bar_el is None:
                continue
            voice_ids = [vid for vid in (bar_el.findtext("Voices") or "").split() if vid != "-1"]
            if not voice_ids or voice_ids[0] not in voices_by_id:
                continue
            v_el = voices_by_id[voice_ids[0]]
            cur_b = 0.0
            for bid in (v_el.findtext("Beats") or "").split():
                b_el = beats_by_id.get(bid)
                if b_el is None:
                    continue
                r_ref = b_el.find("Rhythm")
                dur_b = rhythm_beats.get(r_ref.attrib["ref"], 0.5) if (r_ref is not None and "ref" in r_ref.attrib) else 0.5
                nids = (b_el.findtext("Notes") or "").split()
                for nid in nids:
                    n_el = notes_by_id.get(nid)
                    if n_el is None:
                        continue
                    tie_el = n_el.find("Tie")
                    if tie_el is not None and tie_el.attrib.get("destination") == "true":
                        continue
                    props = {pr.attrib.get("name", ""): pr for pr in n_el.findall("./Properties/Property")}
                    midi_txt = props["Midi"].findtext("Number") if "Midi" in props else None
                    midi_p = int(midi_txt) if midi_txt and midi_txt.isdigit() else 60

                    str_val = None
                    fret_val = None
                    if not is_drum and "String" in props and "Fret" in props and tuning:
                        gpif_s = int(props["String"].findtext("String") or 0)
                        str_val = max(1, min(len(tuning), len(tuning) - gpif_s))
                        fret_val = int(props["Fret"].findtext("Fret") or 0)

                    t0 = round(bm.start_sec + cur_b * beat_sec, 4)
                    t1 = round(t0 + dur_b * beat_sec, 4)
                    t_notes.append(
                        NoteEvent(
                            start_sec=t0,
                            end_sec=t1,
                            pitch=midi_p,
                            velocity=92,
                            bar=m_idx,
                            beat_pos=round(cur_b, 4),
                            duration_beats=round(dur_b, 4),
                            string=str_val,
                            fret=fret_val,
                            palm_mute=("PalmMuted" in props),
                            dead_note=("Muted" in props),
                            vibrato=(n_el.find("Vibrato") is not None),
                            let_ring=(n_el.find("LetRing") is not None),
                            hammer_pull=("HopoOrigin" in props),
                            bend=("Bended" in props),
                            bend_semitones=1.0 if ("Bended" in props) else 0.0,
                            slide=("Slide" in props),
                            slide_type="shift" if ("Slide" in props) else None,
                        )
                    )
                cur_b += dur_b

        med_p = float(np.median([n.pitch for n in t_notes])) if t_notes else 60.0
        role = _infer_track_role(t_name, prog, is_drum, med_p, seen_guitar_roles)
        if role in ("lead_guitar", "rhythm_guitar"):
            seen_guitar_roles.add(role)
        tracks.append(
            TrackScore(
                name=t_name,
                role=role,
                midi_program=0 if is_drum else prog,
                is_percussion=is_drum,
                tuning=[] if (is_drum or role == "keyboard") else (tuning or (list(STANDARD_BASS_TUNING) if role == "bass" else list(STANDARD_GUITAR_TUNING))),
                capo=capo,
                notes=t_notes,
            )
        )

    return BandScore(title=title, artist=artist, source_audio=str(p), grid=grid, tracks=tracks)


def import_external_score(score_path: str | Path) -> BandScore:
    """Auto-detect format (`.mid/.midi`, `.musicxml/.mxl/.xml`, `.gp3/.gp4/.gp5`, `.gp`) and import into BandScore."""
    p = Path(score_path).resolve()
    ext = p.suffix.lower()
    if ext in (".mid", ".midi"):
        return import_midi(p)
    if ext in (".xml", ".musicxml", ".mxl"):
        return import_musicxml(p)
    if ext in (".gp3", ".gp4", ".gp5"):
        return import_gp5(p)
    if ext == ".gp":
        return import_gp7(p)
    raise ValueError(f"Unsupported external score format '{ext}'. Supported: .mid, .midi, .musicxml, .mxl, .xml, .gp5, .gp4, .gp3, .gp")
