import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from band_tab_ai.audition import run_audition
from band_tab_ai.gate import GateThresholds, run_quality_gate
from band_tab_ai.gp_writer import write_band_gp
from band_tab_ai.rhythm import audit_rhythm, compare_rhythm, rhythm_reference, sounding_notes, stem_groups
from band_tab_ai.schema import STANDARD_BASS_TUNING, BandScore, BarMeta, BeatGrid, NoteEvent, TrackScore


# Same pitch and attack count, different placement of rests and paired sixteenths.
SYNCOPATED = [0, 2, 6, 7, 8, 10, 14, 15]
EVEN = list(range(0, 16, 2))


def _score(slots: list[int], count: int = 1) -> BandScore:
    bars = [BarMeta(bar_num=i + 1, start_sec=2 * i, end_sec=2 * i + 2) for i in range(count)]
    grid = BeatGrid(
        bpm=120, bars=bars, total_bars=count, bar_duration_sec=2, first_downbeat_sec=0,
        downbeat_times=[b.start_sec for b in bars], beat_times=[],
    )
    bass = TrackScore(name="Bass", role="bass", midi_program=33, tuning=STANDARD_BASS_TUNING)
    for bar in bars:
        for slot in slots:
            t = bar.start_sec + slot / 8
            bass.notes.append(NoteEvent(
                pitch=40, string=2, fret=2, bar=bar.bar_num, beat_pos=slot / 4,
                start_sec=t, end_sec=t + 0.125, duration_beats=0.25,
            ))
    return BandScore(title="Test", source_audio="test.wav", grid=grid, tracks=[bass])


def _stem(work: Path, times: list[float], duration: float = 2, length: float = 0.08) -> Path:
    sr = 22050
    audio = np.zeros(round(duration * sr))
    t = np.arange(round(sr * length)) / sr
    tone = np.sin(2 * np.pi * 110 * t) * np.exp(-t)
    for start in times:
        i = round(sr * start)
        audio[i:i + len(tone)] = tone
    path = work / "stems/bass.wav"
    path.parent.mkdir(exist_ok=True)
    sf.write(path, audio, sr)
    return path


def test_repeated_bass_rhythm_is_checked_before_pitch_and_after_quantization(tmp_path):
    times = [s / 8 + offset for offset in (0, 2) for s in SYNCOPATED]
    _stem(tmp_path, times, duration=4)
    score = _score(EVEN, 2)
    bars = score.grid.bars
    ref = rhythm_reference(tmp_path, bars)["stems/bass.wav"]
    assert ref[0]["attacks_sec"] == pytest.approx(times[:8], abs=0.02)
    assert ref[0]["sounding"] == [s + 1 for s in SYNCOPATED]

    # A model can retain the correct raw timestamps while quantizing to the wrong notes.
    for note, t in zip(score.tracks[0].notes, times):
        note.start_sec, note.end_sec = t, t + 0.125
    before = score.model_dump()
    result = compare_rhythm(bars, ref, score.tracks)
    assert score.model_dump() == before
    assert result["detected_attacks"] == result["score_attacks"] == 16
    assert result["onset_f1_pct"] == 75
    assert [d["bar"] for d in result["differences"]] == [1, 2]
    first = result["differences"][0]
    assert first["missing_in_score_sec"] == pytest.approx([0.875, 1.875], abs=0.02)
    assert first["extra_in_score_sec"] == [0.5, 1.5]
    assert first["missing_activity"] == [8, 16]
    assert first["extra_activity"] == [5, 13]
    fixed = compare_rhythm(bars, ref, _score(SYNCOPATED, 2).tracks)
    assert fixed["onset_f1_pct"] == 100
    assert fixed["differences"] == []


def test_ties_preserve_holds_in_audition_and_native_export(tmp_path):
    score = _score([14, 15], 2)
    track = score.tracks[0]
    track.notes[2:] = _score([0, 1], 2).tracks[0].notes[2:]
    track.notes[0].tie_to_next = track.notes[1].tie_to_next = True
    # The next same-pitch attack after the tie chain must still sound.
    notes = sounding_notes(track, score.grid.bars)
    assert [(n.start_sec, n.end_sec) for n in notes] == [(1.75, 2.125), (2.125, 2.25)]
    gp = tmp_path / "test.gp"
    write_band_gp(score, gp)
    with zipfile.ZipFile(gp) as archive:
        root = ET.fromstring(archive.read("Content/score.gpif"))
    ties = root.findall("./Notes/Note/Tie")
    assert [(t.get("origin"), t.get("destination")) for t in ties] == [
        ("true", "false"), ("true", "true"), ("false", "true"),
    ]

    # Changed string or pitch and a rest all break continuity.
    for update in ({"string": 3}, {"pitch": 41}, {"beat_pos": 0.125}):
        other = track.model_copy(deep=True)
        other.notes[2] = other.notes[2].model_copy(update=update)
        assert len(sounding_notes(other, score.grid.bars)) == 3
        write_band_gp(score.model_copy(update={"tracks": [other]}), gp)
        with zipfile.ZipFile(gp) as archive:
            xml = ET.fromstring(archive.read("Content/score.gpif"))
        assert len(xml.findall("./Notes/Note/Tie")) == 2


def test_silent_stem_and_empty_score_are_distinct(tmp_path):
    score = _score([])
    _stem(tmp_path, [])
    silent, = audit_rhythm(score, tmp_path)
    assert silent["onset_f1_pct"] is None and not silent["differences"]
    extra, = audit_rhythm(_score([0]), tmp_path)
    assert extra["onset_f1_pct"] == 0 and extra["differences"][0]["extra_in_score_sec"] == [0]
    _stem(tmp_path, [0.5])
    missing, = audit_rhythm(score, tmp_path)
    assert missing["onset_f1_pct"] == 0 and missing["detected_attacks"] == 1


def test_sustain_and_release_are_independent_of_attack_accuracy(tmp_path):
    _stem(tmp_path, [0], length=1)
    score = _score([0])
    for beats, missing, extra in [(1, [5, 6, 7, 8], []), (2, [], []), (3, [], [9, 10, 11, 12])]:
        score.tracks[0].notes[0].duration_beats = beats
        result, = audit_rhythm(score, tmp_path)
        assert result["onset_f1_pct"] == 100
        if missing or extra:
            diff, = result["differences"]
            assert diff["missing_activity"] == missing
            assert diff["extra_activity"] == extra
        else:
            assert not result["differences"]


def test_chords_and_simultaneous_drum_hits_count_once(tmp_path):
    path = _stem(tmp_path, [0])
    score = _score([0])
    track = score.tracks[0]
    track.notes.append(track.notes[0].model_copy(update={"string": 1, "pitch": 43, "fret": 0}))
    result, = audit_rhythm(score, tmp_path)
    assert result["score_attacks"] == result["matched_attacks"] == 1
    track.role, track.is_percussion = "drums", True
    track.notes[0].duration_beats = 4
    path.rename(path.with_name("drums.wav"))
    drums, = audit_rhythm(score, tmp_path)
    assert drums["differences"] == []


def test_variable_meter_and_short_stem_do_not_create_spurious_errors(tmp_path):
    score = _score([0, 2, 4], 2)
    bar = BarMeta(bar_num=1, start_sec=0.2, end_sec=1.8, time_sig_num=6, time_sig_den=8,
                  beat_times=[0.2, 0.5, 0.85, 1.1, 1.3, 1.55])
    score.grid.bars[0] = bar
    _stem(tmp_path, [0.2, 0.5], duration=0.8)
    result, = audit_rhythm(score, tmp_path)
    assert result["bars_checked"] == 1
    assert result["score_attacks"] == result["matched_attacks"] == 2
    assert not result["differences"]


def test_shared_or_missing_guitar_references_keep_every_part(tmp_path):
    score = _score([])
    score.tracks = [
        TrackScore(name=f"Guitar {i}", role=role, midi_program=29, pan=pan,
                   notes=[NoteEvent(start_sec=i / 2, end_sec=i / 2 + 0.25, pitch=55)])
        for i, (role, pan) in enumerate([("lead_guitar", 12), ("rhythm_guitar", 4), ("rhythm_guitar", 8)])
    ]
    report = run_audition(score, tmp_path)
    assert [r["skipped"] for r in report["rhythm_audit"]] == ["missing stem"] * 3
    audio, sr = sf.read(report["synth_files"]["guitars"])
    for i in range(3):
        assert np.any(audio[i * sr // 2:i * sr // 2 + sr // 4])
    mixed = tmp_path / "stems/guitar.wav"
    mixed.parent.mkdir()
    mixed.touch()
    assert stem_groups(score, tmp_path) == {mixed: [0, 1, 2]}
    pan = tmp_path / "pan_stems"
    pan.mkdir()
    paths = [pan / "guitar_hard_R.wav", pan / "guitar_hard_L.wav", pan / "guitar_center.wav"]
    for path in paths:
        path.touch()
    assert stem_groups(score, tmp_path) == {p: [i] for i, p in enumerate(paths)}


def test_bass_only_audition_and_strict_gate(tmp_path):
    _stem(tmp_path, [s / 8 for s in SYNCOPATED])
    score = _score(EVEN)
    report = run_audition(score, tmp_path, top_k_windows=0, explicit_range=(1, 1))
    rhythm, = report["rhythm_audit"]
    pair, sr = sf.read(rhythm["ab_stereo"])
    assert pair.shape == (2 * sr, 2)
    assert np.all(np.max(np.abs(pair), axis=0) > 0.5)
    assert json.loads((tmp_path / "audition/audition_report.json").read_text("utf8"))["rhythm_audit"] == [rhythm]
    for strict in (False, True):
        th = GateThresholds(enforce_audio_heuristics=strict, min_onset_f1_pct=90, min_bass_root_align_pct=0)
        gate = run_quality_gate(score, tmp_path, thresholds=th)
        metric = next(m for m in gate["p1_metrics"] if m["id"] == "rhythm_bass_onset_f1_pct")
        assert metric["value"] == 75 and not metric["passed"]
        assert gate["status"] == ("FAIL" if strict else "PASS")
        fix = next(f for f in gate["fix_list"] if f["category"] == "rhythm")
        assert (fix["bar"], fix["beat"]) == (1, 2)


def test_recurring_verse_mismatch_surfaces_even_when_song_passes(tmp_path):
    # The fourth repeat really is even. It must not be included in the warning.
    times = [2 * i + s / 8 for i in range(4) for s in (SYNCOPATED if i < 3 else EVEN)]
    _stem(tmp_path, times, duration=8)
    score = _score(EVEN, 4)
    gate = run_quality_gate(score, tmp_path)
    assert gate["status"] == "PASS"
    fix = next(f for f in gate["fix_list"] if f["category"] == "rhythm")
    assert fix["severity"] == "INFO" and "in 3 bars" in fix["detail"]
    report = json.loads((tmp_path / "audition/audition_report.json").read_text("utf8"))
    result, = report["rhythm_audit"]
    assert result["onset_f1_pct"] > GateThresholds().min_onset_f1_pct
    assert {(r["kind"], r["sixteenth"]) for r in result["recurring"]} == {
        ("missing", 8), ("missing", 16), ("extra", 5), ("extra", 13),
    }
    assert all(r["bars"] == [1, 2, 3] for r in result["recurring"])
