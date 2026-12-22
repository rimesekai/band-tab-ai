from __future__ import annotations

from pathlib import Path
import numpy as np
import soundfile as sf

from band_tab_ai.audition import run_audition, synthesize_track
from band_tab_ai.fretboard import solve_track_fretboard
from band_tab_ai.gp_writer import write_band_gp
from band_tab_ai.harness_setup import SUPPORTED_HARNESSES, install_harness_pack
from band_tab_ai.microscope import (
    audit_band_score,
    pan_subseparate_guitar,
    scan_guitar_pan_profile,
    validate_gp_file,
)
from band_tab_ai.schema import (
    BandScore,
    BarMeta,
    BeatGrid,
    NoteEvent,
    STANDARD_BASS_TUNING,
    STANDARD_GUITAR_TUNING,
    SectionTechniqueHint,
    TrackScore,
)


def _make_sample_grid(bpm: float = 120.0, total_bars: int = 2) -> BeatGrid:
    bar_dur = 4.0 * (60.0 / bpm)
    bars = []
    for i in range(total_bars):
        t0 = round(i * bar_dur, 4)
        t1 = round((i + 1) * bar_dur, 4)
        bars.append(
            BarMeta(
                bar_num=i + 1,
                start_sec=t0,
                end_sec=t1,
                time_sig_num=4,
                time_sig_den=4,
                bpm=bpm,
                beat_times=[round(t0 + k * (bar_dur / 4.0), 4) for k in range(4)],
            )
        )
    return BeatGrid(
        bpm=bpm,
        time_signature_num=4,
        time_signature_den=4,
        downbeat_times=[b.start_sec for b in bars],
        beat_times=[t for b in bars for t in b.beat_times],
        first_downbeat_sec=0.0,
        total_bars=total_bars,
        bar_duration_sec=bar_dur,
        bars=bars,
        tracker_backend="test",
    )


def test_native_gp_writer_utf8_and_full_band(tmp_path: Path) -> None:
    """Verify native UTF-8 .gp generation with CJK metadata, all track types & expressive FX."""
    grid = _make_sample_grid(bpm=135.0, total_bars=2)
    lead = TrackScore(
        name="主音吉他 Lead",
        role="lead_guitar",
        midi_program=29,
        tuning=list(STANDARD_GUITAR_TUNING),
        notes=[
            NoteEvent(start_sec=0.0, end_sec=0.22, pitch=64, velocity=96, bar=1, beat_pos=0.0, duration_beats=0.5, string=2, fret=5, vibrato=True),
            NoteEvent(start_sec=0.22, end_sec=0.44, pitch=65, velocity=96, bar=1, beat_pos=0.5, duration_beats=0.5, string=2, fret=6, slide=True, slide_type="shift"),
            NoteEvent(start_sec=0.44, end_sec=0.66, pitch=67, velocity=98, bar=1, beat_pos=1.0, duration_beats=0.5, string=2, fret=8, bend=True, bend_semitones=1.0),
            NoteEvent(start_sec=0.66, end_sec=1.10, pitch=72, velocity=100, bar=1, beat_pos=1.5, duration_beats=1.0, string=1, fret=8),
        ],
    )
    rhythm = TrackScore(
        name="节奏吉他 Rhythm",
        role="rhythm_guitar",
        midi_program=30,
        tuning=list(STANDARD_GUITAR_TUNING),
        notes=[
            NoteEvent(start_sec=0.0, end_sec=0.44, pitch=48, velocity=90, bar=1, beat_pos=0.0, duration_beats=1.0, string=5, fret=3, palm_mute=True, brush_dir="down"),
            NoteEvent(start_sec=0.0, end_sec=0.44, pitch=55, velocity=90, bar=1, beat_pos=0.0, duration_beats=1.0, string=4, fret=5, palm_mute=True, brush_dir="down"),
        ],
    )
    bass = TrackScore(
        name="电贝斯 Bass",
        role="bass",
        midi_program=33,
        tuning=list(STANDARD_BASS_TUNING),
        notes=[
            NoteEvent(start_sec=0.0, end_sec=0.44, pitch=36, velocity=94, bar=1, beat_pos=0.0, duration_beats=1.0, string=3, fret=3),
        ],
    )
    drums = TrackScore(
        name="鼓组 Drums",
        role="drums",
        midi_program=0,
        is_percussion=True,
        tuning=[],
        notes=[
            NoteEvent(start_sec=0.0, end_sec=0.2, pitch=36, velocity=100, bar=1, beat_pos=0.0, duration_beats=0.5),
            NoteEvent(start_sec=0.44, end_sec=0.64, pitch=38, velocity=100, bar=1, beat_pos=1.0, duration_beats=0.5),
        ],
    )
    pad = TrackScore(
        name="合成器 Pad",
        role="keyboard",
        midi_program=48,
        tuning=[],
        notes=[
            NoteEvent(start_sec=0.0, end_sec=1.77, pitch=60, velocity=64, bar=1, beat_pos=0.0, duration_beats=4.0),
            NoteEvent(start_sec=0.0, end_sec=1.77, pitch=67, velocity=64, bar=1, beat_pos=0.0, duration_beats=4.0),
        ],
    )

    score = BandScore(
        title="テスト曲 测试乐谱",
        artist="Test Band",
        source_audio="synthetic.wav",
        grid=grid,
        sections=[SectionTechniqueHint(label="前奏 Intro", start_bar=1, end_bar=2, notes_summary="测试段落")],
        tracks=[lead, rhythm, bass, drums, pad],
    )

    gp_out = tmp_path / "test_band.gp"
    write_band_gp(score, gp_out)
    info = validate_gp_file(gp_out)
    assert info["master_bars"] == 2
    assert len(info["tracks"]) == 5
    assert info["tracks"][0] == "主音吉他 Lead"
    assert info["notes"] >= 10


def test_fretboard_hard_playability_guard_rejects_impossible_stretches() -> None:
    """Verify fretboard solver enforces max_span <= 4f even when fed an impossible chord (e.g. F2 + B5)."""
    impossible_chord = TrackScore(
        name="Rhythm",
        role="rhythm_guitar",
        midi_program=30,
        tuning=list(STANDARD_GUITAR_TUNING),
        notes=[
            NoteEvent(start_sec=0.0, end_sec=0.5, pitch=41, velocity=95, bar=1, beat_pos=0.0, duration_beats=1.0),  # F2 (fret 1)
            NoteEvent(start_sec=0.0, end_sec=0.5, pitch=48, velocity=95, bar=1, beat_pos=0.0, duration_beats=1.0),  # C3 (fret 3)
            NoteEvent(start_sec=0.0, end_sec=0.5, pitch=83, velocity=70, bar=1, beat_pos=0.0, duration_beats=1.0),  # B5 (fret 19!)
        ],
    )
    solved = solve_track_fretboard(impossible_chord, sections=[])
    frets = [n.fret for n in solved.notes if n.fret is not None and n.fret > 0]
    assert len(frets) >= 2
    assert (max(frets) - min(frets)) <= 4


def test_diatonic_and_half_step_clash_audit() -> None:
    """Verify V5 audit accurately flags out-of-key Lead notes and Rhythm-vs-Lead minor-2nd clashes."""
    grid = _make_sample_grid()
    lead = TrackScore(
        name="Lead",
        role="lead_guitar",
        midi_program=29,
        tuning=list(STANDARD_GUITAR_TUNING),
        notes=[
            NoteEvent(start_sec=0.0, end_sec=0.5, pitch=66, velocity=90, bar=1, beat_pos=0.0, duration_beats=1.0, string=2, fret=7),  # F#4 (non-diatonic!)
            NoteEvent(start_sec=0.5, end_sec=1.0, pitch=60, velocity=90, bar=1, beat_pos=1.0, duration_beats=1.0, string=3, fret=5),  # C4 (clashes with B3!)
        ],
    )
    rhythm = TrackScore(
        name="Rhythm",
        role="rhythm_guitar",
        midi_program=30,
        tuning=list(STANDARD_GUITAR_TUNING),
        notes=[
            NoteEvent(start_sec=0.0, end_sec=1.0, pitch=59, velocity=85, bar=1, beat_pos=0.0, duration_beats=2.0, string=3, fret=4),  # B3
        ],
    )
    score = BandScore(title="Audit Test", artist="Test", source_audio="x.wav", grid=grid, sections=[], tracks=[lead, rhythm])
    report = audit_band_score(score, key_root="C", mode="major")
    assert report["non_diatonic_lead_count"] == 1
    assert report["non_diatonic_lead"][0]["note"] == "F#4"
    assert report["half_step_clash_bar_count"] == 1
    assert 1 in report["half_step_clash_bars"]


def test_pan_subseparate_guitar_synthetic_stereo(tmp_path: Path) -> None:
    """Verify stereo azimuth sub-separation isolates Left, Center, and Right sources cleanly."""
    sr = 22050
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    sig_L = 0.5 * np.sin(2 * np.pi * 220.0 * t)   # Hard-left 220 Hz
    sig_C = 0.5 * np.sin(2 * np.pi * 440.0 * t)   # Center 440 Hz
    sig_R = 0.5 * np.sin(2 * np.pi * 880.0 * t)   # Hard-right 880 Hz
    stereo = np.stack([sig_L + sig_C, sig_R + sig_C], axis=1)

    wav_in = tmp_path / "guitar_synth.wav"
    sf.write(str(wav_in), stereo, sr)
    res = pan_subseparate_guitar(wav_in, tmp_path / "pan")
    assert Path(res["hard_L"]).exists()
    assert Path(res["center"]).exists()
    assert Path(res["hard_R"]).exists()
    assert float(res["rms_L"]) > 0.1
    assert float(res["rms_C"]) > 0.1
    assert float(res["rms_R"]) > 0.1


def test_3ch_pan_profile_detects_dual_lr_counterpoint() -> None:
    """Verify 3-channel pan profiler distinguishes Dual L/R Counterpoint from Center Lead."""
    sr = 22050
    grid = _make_sample_grid(bpm=120.0, total_bars=2)
    n = int(grid.bars[-1].end_sec * sr)
    t = np.linspace(0, grid.bars[-1].end_sec, n, endpoint=False, dtype=np.float32)
    yL = 0.5 * np.sin(2 * np.pi * 523.25 * t)  # Loud C5 on Hard-Left
    yR = 0.45 * np.sin(2 * np.pi * 659.25 * t)  # Loud E5 on Hard-Right
    yC = 0.05 * np.sin(2 * np.pi * 440.0 * t)   # Quiet Center
    prof = scan_guitar_pan_profile(yL, yC, yR, sr, grid, bars_per_window=2)
    assert len(prof) == 1
    assert prof[0]["dual_lr_counterpoint"] is True
    assert prof[0]["dominant"] == "L"


def test_audition_synthesis_and_residual_ab_export(tmp_path: Path) -> None:
    """Verify zero-dependency synthesizer & bar-level residual A/B exporter end-to-end."""
    grid = _make_sample_grid(bpm=120.0, total_bars=2)
    lead = TrackScore(
        name="Lead",
        role="lead_guitar",
        midi_program=29,
        tuning=list(STANDARD_GUITAR_TUNING),
        notes=[
            NoteEvent(start_sec=0.0, end_sec=0.5, pitch=64, velocity=96, bar=1, beat_pos=0.0, duration_beats=1.0, string=2, fret=5, vibrato=True),
            NoteEvent(start_sec=0.5, end_sec=1.0, pitch=67, velocity=96, bar=1, beat_pos=1.0, duration_beats=1.0, string=2, fret=8),
            NoteEvent(start_sec=2.0, end_sec=3.0, pitch=72, velocity=96, bar=2, beat_pos=0.0, duration_beats=2.0, string=1, fret=8),
        ],
    )
    drums = TrackScore(
        name="Drums",
        role="drums",
        midi_program=0,
        is_percussion=True,
        tuning=[],
        notes=[
            NoteEvent(start_sec=0.0, end_sec=0.2, pitch=36, velocity=100, bar=1, beat_pos=0.0, duration_beats=0.5),
            NoteEvent(start_sec=0.5, end_sec=0.7, pitch=38, velocity=100, bar=1, beat_pos=1.0, duration_beats=0.5),
        ],
    )
    score = BandScore(title="Audition Test", artist="Test", source_audio="x.wav", grid=grid, sections=[], tracks=[lead, drums])

    # Create synthetic "original" center stem matching Bar 1 (E4, G4) but differing on Bar 2 (D4 instead of C5)
    sr = 22050
    wdir = tmp_path / "work"
    (wdir / "pan_stems").mkdir(parents=True)
    (wdir / "stems").mkdir(parents=True)
    ref_lead = synthesize_track(lead, total_sec=4.0, sr=sr)
    # Perturb bar 2 so Bar 2 clearly has higher residual than Bar 1!
    t2 = np.linspace(0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    ref_lead[2 * sr : 4 * sr] = 0.25 * np.sin(2 * np.pi * 293.66 * t2)  # D4 instead of C5
    sf.write(str(wdir / "pan_stems" / "guitar_center.wav"), ref_lead, sr)
    sf.write(str(wdir / "stems" / "guitar.wav"), np.stack([ref_lead, ref_lead], axis=1), sr)

    rep = run_audition(score, work_dir=wdir, top_k_windows=1, window_bars=1, sr=sr)
    assert Path(rep["synth_files"]["lead"]).exists()
    assert Path(rep["synth_files"]["full_band"]).exists()
    assert rep["residual_overview_png"] and Path(rep["residual_overview_png"]).exists()
    assert len(rep["top_mismatch_windows"]) == 1
    # Bar 2 (perturbed) MUST rank as the highest-residual bar!
    assert rep["top_mismatch_windows"][0]["bar_start"] == 2
    assert len(rep["ab_clips"]) == 1
    assert Path(rep["ab_clips"][0]["ab_stereo"]).exists()
    assert Path(rep["ab_clips"][0]["sequential_for_llm"]).exists()
    # Verify structured Missing/Extra per-beat diagnostics catch D4 missing & C5 wrong on Bar 2!
    diag_b2 = rep["bar_diagnostics"]["B002_002"]
    assert any(x["note"] == "D4" for x in diag_b2["missing_in_score"])
    assert any(x["note"] == "C5" for x in diag_b2["extra_or_wrong_in_score"])


def test_init_harness_installs_all_profiles(tmp_path: Path) -> None:
    """Verify all 4 Harness adapter packs install cleanly with expected entry files."""
    for h in SUPPORTED_HARNESSES:
        out_files = install_harness_pack(h, tmp_path / h)
        assert len(out_files) >= 1
        assert all(p.exists() and p.stat().st_size > 100 for p in out_files)


def test_hmm_dynamic_key_map_detects_jrock_semitone_modulation() -> None:
    """Verify Viterbi HMM tracks C major (Bars 1-8) -> Db major (+1st lift, Bars 9-16) without 1-bar flicker."""
    from band_tab_ai.harmony import estimate_key_map_from_chroma

    c_maj = np.array([1.0, 0.0, 0.5, 0.0, 0.8, 0.6, 0.0, 0.9, 0.0, 0.6, 0.0, 0.4], dtype=np.float64)
    # 1-bar borrowed Bb chord inside C major must NOT trigger a spurious key flip!
    bb_borrowed = np.array([0.2, 0.0, 0.7, 0.0, 0.0, 0.8, 0.0, 0.2, 0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    db_maj = np.roll(c_maj, 1)  # +1 semitone lift (C -> C#/Db)

    bars = np.vstack([c_maj] * 5 + [bb_borrowed] + [c_maj] * 2 + [db_maj] * 8)
    segs = estimate_key_map_from_chroma(bars, min_segment_bars=4)
    assert len(segs) == 2
    assert segs[0].key_root == "C" and segs[0].mode == "major"
    assert segs[0].start_bar == 1 and segs[0].end_bar == 8
    assert segs[1].key_root == "C#" and segs[1].mode == "major"
    assert segs[1].start_bar == 9 and segs[1].end_bar == 16


def test_jrock_chromatic_whitelist_and_harmonic_ghost_detection() -> None:
    """Verify J-Rock passing tones, V/vi secondary dominant, borrowed bVII pass cleanly while +19st ghost fails."""
    from band_tab_ai.harmony import classify_non_diatonic_notes

    grid = _make_sample_grid(bpm=120.0, total_bars=4)
    lead = TrackScore(
        name="Lead",
        role="lead_guitar",
        midi_program=29,
        tuning=list(STANDARD_GUITAR_TUNING),
        notes=[
            # Bar 1: Chromatic passing tone E4 -> F4 -> F#4 -> G4 (legitimate!)
            NoteEvent(start_sec=0.0, end_sec=0.25, pitch=64, bar=1, beat_pos=0.0, duration_beats=0.5, string=2, fret=5),
            NoteEvent(start_sec=0.25, end_sec=0.50, pitch=65, bar=1, beat_pos=0.5, duration_beats=0.5, string=2, fret=6),
            NoteEvent(start_sec=0.50, end_sec=0.75, pitch=66, bar=1, beat_pos=1.0, duration_beats=0.5, string=2, fret=7),
            NoteEvent(start_sec=0.75, end_sec=1.00, pitch=67, bar=1, beat_pos=1.5, duration_beats=0.5, string=2, fret=8),
            # Bar 2: V/vi secondary dominant G#4 resolving up to A4 over E bass (legitimate!)
            NoteEvent(start_sec=2.0, end_sec=2.5, pitch=68, bar=2, beat_pos=0.0, duration_beats=1.0, string=2, fret=9),
            NoteEvent(start_sec=2.5, end_sec=3.0, pitch=69, bar=2, beat_pos=1.0, duration_beats=1.0, string=2, fret=10),
            # Bar 3: Borrowed bVII (Bb4) corroborated by Bb bass root (legitimate!)
            NoteEvent(start_sec=4.0, end_sec=5.0, pitch=70, bar=3, beat_pos=0.0, duration_beats=2.0, string=1, fret=6),
            # Bar 4: Distortion 3rd-harmonic ghost F#4 (+19st above B2=47 in Rhythm!) -> must be flagged!
            NoteEvent(start_sec=6.0, end_sec=7.0, pitch=66, bar=4, beat_pos=0.0, duration_beats=2.0, string=2, fret=7),
        ],
    )
    rhythm = TrackScore(
        name="Rhythm",
        role="rhythm_guitar",
        midi_program=30,
        tuning=list(STANDARD_GUITAR_TUNING),
        notes=[
            NoteEvent(start_sec=6.0, end_sec=7.0, pitch=47, bar=4, beat_pos=0.0, duration_beats=2.0, string=5, fret=2),  # B2 -> +19st = F#4(66)
        ],
    )
    bass = TrackScore(
        name="Bass",
        role="bass",
        midi_program=33,
        tuning=list(STANDARD_BASS_TUNING),
        notes=[
            NoteEvent(start_sec=2.0, end_sec=3.0, pitch=40, bar=2, beat_pos=0.0, duration_beats=2.0, string=4, fret=0),  # E2 (V/vi)
            NoteEvent(start_sec=4.0, end_sec=5.0, pitch=46, bar=3, beat_pos=0.0, duration_beats=2.0, string=3, fret=1),  # Bb2 (bVII)
        ],
    )
    score = BandScore(title="JRock Harmony", artist="Test", source_audio="x.wav", grid=grid, tracks=[lead, rhythm, bass])
    cls = classify_non_diatonic_notes(score, fallback_root="C", fallback_mode="major")
    assert cls["legitimate_count"] == 3
    assert cls["unexplained_count"] == 1
    assert cls["harmonic_ghost_count"] == 1
    assert cls["harmonic_ghosts"][0]["bar"] == 4 and cls["harmonic_ghosts"][0]["note"] == "F#4"


def test_gp_writer_v08_hopo_triplets_prebend_harmonic_crossbar_tie_and_key_change(tmp_path: Path) -> None:
    """Verify v0.8 GPIF XML emits HopoOrigin/HopoDestination, PrimaryTuplet, Pre-Bend, Natural Harmonic, Cross-bar Tie & per-bar Key."""
    import xml.etree.ElementTree as ET
    import zipfile
    from band_tab_ai.schema import KeySegment

    grid = _make_sample_grid(bpm=140.0, total_bars=2)
    lead = TrackScore(
        name="Lead",
        role="lead_guitar",
        midi_program=29,
        tuning=list(STANDARD_GUITAR_TUNING),
        notes=[
            # Hammer-on pair on string 2 (fret 5 -> fret 7)
            NoteEvent(start_sec=0.0, end_sec=0.2, pitch=64, bar=1, beat_pos=0.0, duration_beats=0.5, string=2, fret=5, hammer_pull=True),
            NoteEvent(start_sec=0.2, end_sec=0.4, pitch=66, bar=1, beat_pos=0.5, duration_beats=0.5, string=2, fret=7),
            # 8th-note triplet group on beat 2 (duration 1/3 beat each)
            NoteEvent(start_sec=0.4, end_sec=0.54, pitch=67, bar=1, beat_pos=1.0, duration_beats=1.0 / 3.0, string=2, fret=8, tuplet=3),
            NoteEvent(start_sec=0.54, end_sec=0.68, pitch=69, bar=1, beat_pos=1.0 + 1.0 / 3.0, duration_beats=1.0 / 3.0, string=2, fret=10, tuplet=3),
            NoteEvent(start_sec=0.68, end_sec=0.82, pitch=71, bar=1, beat_pos=1.0 + 2.0 / 3.0, duration_beats=1.0 / 3.0, string=1, fret=7, tuplet=3),
            # Natural harmonic at beat 3 + cross-bar tie into bar 2
            NoteEvent(start_sec=0.85, end_sec=1.28, pitch=76, bar=1, beat_pos=2.0, duration_beats=1.0, string=1, fret=12, harmonic="natural"),
            NoteEvent(start_sec=1.28, end_sec=2.14, pitch=72, bar=1, beat_pos=3.0, duration_beats=1.0, string=1, fret=8, tie_to_next=True),
            # Bar 2 Beat 0 continuation + Pre-bend release
            NoteEvent(start_sec=1.71, end_sec=2.14, pitch=72, bar=2, beat_pos=0.0, duration_beats=1.0, string=1, fret=8),
            NoteEvent(start_sec=2.14, end_sec=2.57, pitch=74, bar=2, beat_pos=1.0, duration_beats=1.0, string=1, fret=10, bend=True, bend_pre=True, bend_release=True, bend_semitones=1.0),
        ],
    )
    score = BandScore(
        title="V08 FX Test",
        artist="Test",
        source_audio="x.wav",
        grid=grid,
        key_map=[
            KeySegment(start_bar=1, end_bar=1, key_root="C", mode="major"),
            KeySegment(start_bar=2, end_bar=2, key_root="D", mode="major"),
        ],
        tracks=[lead],
    )
    gp_out = tmp_path / "v08_fx.gp"
    write_band_gp(score, gp_out)
    with zipfile.ZipFile(gp_out, "r") as zf:
        xml_text = zf.read("Content/score.gpif").decode("utf-8")
    root = ET.fromstring(xml_text.encode("utf-8"))
    assert "HopoOrigin" in xml_text and "HopoDestination" in xml_text
    assert '<PrimaryTuplet num="3" den="2" />' in xml_text
    assert "<HType>Natural</HType>" in xml_text
    assert '<Property name="BendOriginValue"><Float>100</Float></Property>' in xml_text
    assert '<Tie origin="true" destination="false" />' in xml_text
    assert '<Tie origin="false" destination="true" />' in xml_text
    keys = [mb.findtext("Key/AccidentalCount") for mb in root.findall(".//MasterBars/MasterBar")]
    assert keys == ["0", "2"]


def test_biomechanical_zero_drop_barre_high_open_pedal_and_ms_transition() -> None:
    """Verify 648mm geometry, 6-string Barre & high-fret+open pedal acceptance, same-string H/P lock, and ms shift speed."""
    from band_tab_ai.fretboard import (
        assign_fingers_to_voicing,
        audit_track_biomechanics,
        evaluate_hand_transition,
        solve_track_fingering,
    )

    # 1. Full 6-string F major E-shape Barre chord (1-3-3-2-1-1) MUST be playable with 4 fingers!
    f_barre = [(6, 1), (5, 3), (4, 3), (3, 2), (2, 1), (1, 1)]
    he_barre = assign_fingers_to_voicing(f_barre, role="rhythm_guitar")
    assert he_barre["playable"] is True and he_barre["is_barre"] is True

    # 2. Classic J-Rock high-fret + open-string pedal (fret 12 + open high E) MUST be playable!
    hi_open = [(3, 12), (1, 0)]
    he_pedal = assign_fingers_to_voicing(hi_open, role="lead_guitar")
    assert he_pedal["playable"] is True

    # 3. Millisecond transition: fret 1 -> fret 15 in 90ms (160 BPM 16th) is IMPOSSIBLE; in 500ms rest is FEASIBLE!
    h1 = assign_fingers_to_voicing([(2, 1)], role="lead_guitar")
    h15 = assign_fingers_to_voicing([(2, 15)], role="lead_guitar")
    assert evaluate_hand_transition(h1, h15, dt_sec=0.090)["feasible"] is False
    assert evaluate_hand_transition(h1, h15, dt_sec=0.500)["feasible"] is True

    # 4. Zero-Drop solver preserves ALL 6 barre chord notes AND locks H/P pair onto the SAME string!
    hopo_track = TrackScore(
        name="Lead",
        role="lead_guitar",
        midi_program=29,
        tuning=list(STANDARD_GUITAR_TUNING),
        notes=[
            NoteEvent(start_sec=0.0, end_sec=0.25, pitch=64, bar=1, beat_pos=0.0, duration_beats=0.5, hammer_pull=True),  # E4
            NoteEvent(start_sec=0.25, end_sec=0.50, pitch=66, bar=1, beat_pos=0.5, duration_beats=0.5),                    # F#4
            NoteEvent(start_sec=0.50, end_sec=0.75, pitch=67, bar=1, beat_pos=1.0, duration_beats=0.5),                    # G4
        ],
    )
    solved, rep = solve_track_fingering(hopo_track, preserve_all_notes=True, bpm=120.0)
    assert rep["zero_drop"] is True
    assert len(solved.notes) == 3
    assert solved.notes[0].string == solved.notes[1].string  # H/P locked on same string!
    bio = audit_track_biomechanics(solved, bpm=120.0)
    assert bio["technique_violation_count"] == 0
    assert bio["unplayable_voicing_count"] == 0


def test_articulate_band_score_detects_bend_and_split_bend_merger(tmp_path: Path) -> None:
    """Verify standalone `articulate_band_score` merges a smoothly bent split 2-note bend into 1 bent note."""
    from band_tab_ai.articulation import articulate_band_score

    sr = 22050
    grid = _make_sample_grid(bpm=120.0, total_bars=1)
    # Synthesize a smooth 1-second full-step bend from D4 (62, 293.66Hz) up to E4 (64, 329.63Hz)
    n = int(1.2 * sr)
    t = np.arange(n, dtype=np.float32) / sr
    ramp = np.clip((t - 0.15) / 0.45, 0.0, 1.0)
    freq = 293.66 * (2.0 ** ((2.0 * ramp) / 12.0))
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    y = (0.5 * np.sin(phase) + 0.25 * np.sin(2.0 * phase)).astype(np.float32)

    wdir = tmp_path / "work"
    (wdir / "pan_stems").mkdir(parents=True)
    (wdir / "stems").mkdir(parents=True)
    sf.write(str(wdir / "pan_stems" / "guitar_center.wav"), y, sr)
    sf.write(str(wdir / "stems" / "guitar.wav"), np.stack([y, y], axis=1), sr)

    # Suppose the initial transcription mistakenly split this bend into D4 (0.0-0.5s) + E4 (0.5-1.0s)
    lead = TrackScore(
        name="Lead",
        role="lead_guitar",
        midi_program=29,
        tuning=list(STANDARD_GUITAR_TUNING),
        notes=[
            NoteEvent(start_sec=0.0, end_sec=0.5, pitch=62, bar=1, beat_pos=0.0, duration_beats=1.0, string=3, fret=7),
            NoteEvent(start_sec=0.5, end_sec=1.0, pitch=64, bar=1, beat_pos=1.0, duration_beats=1.0, string=3, fret=9),
        ],
    )
    score = BandScore(title="Bend Test", artist="Test", source_audio="x.wav", grid=grid, tracks=[lead])
    updated, rep = articulate_band_score(score, work_dir=wdir, lead_channel="center", apply_confidence=0.80, merge_split_bends=True)
    assert rep["merged_split_bends"] == 1
    assert len(updated.tracks[0].notes) == 1
    assert updated.tracks[0].notes[0].bend is True
    assert updated.tracks[0].notes[0].bend_semitones == 1.0


def test_zoom_microscope_renders_16th_grid_and_table(tmp_path: Path) -> None:
    """Verify `render_zoom_microscope` renders a crisp 16th-note close-up PNG & numeric table."""
    from band_tab_ai.microscope import render_zoom_microscope
    from band_tab_ai.schema import save_json

    sr = 22050
    grid = _make_sample_grid(bpm=120.0, total_bars=2)
    wdir = tmp_path / "work"
    (wdir / "pan_stems").mkdir(parents=True)
    (wdir / "stems").mkdir(parents=True)
    save_json(grid, wdir / "beat_grid.json")

    t = np.linspace(0, 4.0, 4 * sr, endpoint=False, dtype=np.float32)
    sig = 0.4 * np.sin(2 * np.pi * 440.0 * t)  # A4
    zeros = np.zeros_like(sig)
    sf.write(str(wdir / "pan_stems" / "guitar_center.wav"), sig, sr)
    sf.write(str(wdir / "pan_stems" / "guitar_hard_L.wav"), zeros, sr)
    sf.write(str(wdir / "pan_stems" / "guitar_hard_R.wav"), zeros, sr)
    sf.write(str(wdir / "stems" / "guitar.wav"), np.stack([sig, sig], axis=1), sr)

    res = render_zoom_microscope(wdir, bar_start=1, bar_end=2, channel="center", subdiv=16)
    assert Path(res["zoom_png"]).exists()
    assert Path(res["zoom_table_txt"]).exists()
    assert res["active_slots"] > 0


def test_quality_gate_pass_and_fail_with_fix_list() -> None:
    """Verify `run_quality_gate` passes a clean J-Rock score and blocks a broken score with actionable fix_list."""
    from band_tab_ai.gate import GateThresholds, run_quality_gate
    from band_tab_ai.schema import KeySegment

    grid = _make_sample_grid(bpm=160.0, total_bars=2)
    # Clean score: C major + legitimate chromatic passing tone F#4 + playable H/P on same string
    clean_lead = TrackScore(
        name="Lead",
        role="lead_guitar",
        midi_program=29,
        tuning=list(STANDARD_GUITAR_TUNING),
        notes=[
            NoteEvent(start_sec=0.0, end_sec=0.1875, pitch=64, bar=1, beat_pos=0.0, duration_beats=0.5, string=2, fret=5, hammer_pull=True),
            NoteEvent(start_sec=0.1875, end_sec=0.375, pitch=65, bar=1, beat_pos=0.5, duration_beats=0.5, string=2, fret=6),
            NoteEvent(start_sec=0.375, end_sec=0.5625, pitch=66, bar=1, beat_pos=1.0, duration_beats=0.5, string=2, fret=7),
            NoteEvent(start_sec=0.5625, end_sec=0.75, pitch=67, bar=1, beat_pos=1.5, duration_beats=0.5, string=2, fret=8),
        ],
    )
    clean_score = BandScore(
        title="Clean JRock",
        artist="Test",
        source_audio="x.wav",
        grid=grid,
        key_map=[KeySegment(start_bar=1, end_bar=2, key_root="C", mode="major")],
        tracks=[clean_lead],
    )
    rep_ok = run_quality_gate(clean_score, thresholds=GateThresholds())
    assert rep_ok["status"] == "PASS"
    assert rep_ok["p0_passed"] is True

    # Broken score: open-string bend + impossible 160 BPM 16th-note jump (fret 1 -> fret 15 in 93ms!) + unexplained F#4
    bad_lead = TrackScore(
        name="Lead",
        role="lead_guitar",
        midi_program=29,
        tuning=list(STANDARD_GUITAR_TUNING),
        notes=[
            NoteEvent(start_sec=0.0, end_sec=0.093, pitch=64, bar=1, beat_pos=0.0, duration_beats=0.25, string=1, fret=0, bend=True, bend_semitones=1.0),
            NoteEvent(start_sec=0.093, end_sec=0.187, pitch=65, bar=1, beat_pos=0.25, duration_beats=0.25, string=1, fret=1),
            NoteEvent(start_sec=0.187, end_sec=0.375, pitch=79, bar=1, beat_pos=0.5, duration_beats=0.5, string=1, fret=15),
            NoteEvent(start_sec=0.75, end_sec=1.125, pitch=66, bar=1, beat_pos=2.0, duration_beats=1.0, string=2, fret=7),
        ],
    )
    bad_score = BandScore(title="Bad Score", artist="Test", source_audio="x.wav", grid=grid, tracks=[bad_lead])
    rep_fail = run_quality_gate(bad_score, thresholds=GateThresholds())
    assert rep_fail["status"] == "FAIL"
    cats = {item["category"] for item in rep_fail["fix_list"]}
    assert "technique_invalid" in cats
    assert "impossible_hand_shift" in cats
    assert "unexplained_non_diatonic" in cats


def _make_gp_import_score() -> BandScore:
    lead = TrackScore(
        name="Lead",
        role="lead_guitar",
        midi_program=29,
        notes=[NoteEvent(start_sec=0, end_sec=0.5, pitch=64, bar=1, beat_pos=0, duration_beats=1, string=1, fret=0)],
    )
    return BandScore(title="音楽", source_audio="test.wav", grid=_make_sample_grid(total_bars=2), tracks=[lead])


def test_gp_roundtrip_preserves_trailing_rest_bar(tmp_path: Path) -> None:
    from band_tab_ai.gp5_writer import write_band_gp5
    from band_tab_ai.importer import import_external_score

    score = _make_gp_import_score()
    for ext, write in [("gp", write_band_gp), ("gp5", write_band_gp5)]:
        imported = import_external_score(write(score, tmp_path / f"export.{ext}"))
        assert imported.grid.total_bars == 2
        assert imported.grid.bars[-1].end_sec == 4
        assert [n.bar for n in imported.tracks[0].notes] == [1]


def test_gp5_import_preserves_utf8_and_legacy_cp1252_text(tmp_path: Path) -> None:
    import guitarpro
    from band_tab_ai.gp5_writer import write_band_gp5
    from band_tab_ai.importer import import_external_score

    score = _make_gp_import_score()
    export = write_band_gp5(score, tmp_path / "utf8.gp5")
    assert import_external_score(export).title == score.title

    # PyGuitarPro reports decoding errors differently for headers and tracks.
    song = guitarpro.parse(str(export), encoding="utf-8")
    path = tmp_path / "legacy.gp5"
    for title, track_name in [("Café", "Lead"), ("Etude", "Mélodie")]:
        song.title = title
        song.tracks[0].name = track_name
        guitarpro.write(song, str(path), encoding="cp1252")
        imported = import_external_score(path)
        assert imported.title == title
        assert imported.tracks[0].name == track_name


def test_universal_importer_midi_musicxml_and_gp7_with_biomechanical_fingering(tmp_path: Path) -> None:
    """Verify `import_external_score` cleanly imports .mid, .musicxml, and .gp and upgrades fingerings."""
    import pretty_midi
    from band_tab_ai.fretboard import solve_track_fingering
    from band_tab_ai.importer import import_external_score

    # 1. MIDI import + biomechanical fingering
    pm = pretty_midi.PrettyMIDI(initial_tempo=140.0)
    gt = pretty_midi.Instrument(program=29, name="Lead Guitar")
    for idx, pitch in enumerate([64, 67, 69, 72]):
        gt.notes.append(pretty_midi.Note(velocity=96, pitch=pitch, start=idx * 0.214, end=(idx + 1) * 0.214))
    bs_inst = pretty_midi.Instrument(program=33, name="Electric Bass")
    bs_inst.notes.append(pretty_midi.Note(velocity=92, pitch=36, start=0.0, end=0.85))
    pm.instruments.extend([gt, bs_inst])
    mid_path = tmp_path / "external_model.mid"
    pm.write(str(mid_path))

    bs_mid = import_external_score(mid_path)
    assert len(bs_mid.tracks) == 2
    assert bs_mid.tracks[0].role == "lead_guitar" and len(bs_mid.tracks[0].notes) == 4
    assert bs_mid.tracks[1].role == "bass" and len(bs_mid.tracks[1].notes) == 1
    solved_lead, rep = solve_track_fingering(bs_mid.tracks[0], preserve_all_notes=True, bpm=bs_mid.grid.bpm)
    assert rep["zero_drop"] is True and rep["unplayable_voicing_count"] == 0
    assert all(n.string is not None and n.fret is not None for n in solved_lead.notes)

    # 2. MusicXML import
    mxml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>Astra Draft</work-title></work>
  <part-list><score-part id="P1"><part-name>Lead Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo="132"/></direction>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration></note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration></note>
    </measure>
  </part>
</score-partwise>"""
    xml_path = tmp_path / "astra_draft.musicxml"
    xml_path.write_text(mxml, encoding="utf-8")
    bs_xml = import_external_score(xml_path)
    assert bs_xml.title == "Astra Draft"
    assert bs_xml.grid.bpm == 132.0
    assert bs_xml.grid.total_bars == 1
    assert [n.pitch for n in bs_xml.tracks[0].notes] == [64, 67, 69]

    # 3. Native .gp round-trip import (plus Vocal track verification!)
    vocal = TrackScore(
        name="Vocal (主唱)",
        role="vocal",
        midi_program=53,
        tuning=[],
        notes=[NoteEvent(start_sec=0.0, end_sec=0.42, pitch=69, bar=1, beat_pos=0.0, duration_beats=1.0)],
    )
    bs_mid.tracks[0] = solved_lead
    bs_mid.tracks.insert(0, vocal)
    gp_path = tmp_path / "roundtrip.gp"
    write_band_gp(bs_mid, gp_path)
    info_v = validate_gp_file(gp_path)
    assert info_v["tracks"][0] == "Vocal (主唱)"
    bs_gp = import_external_score(gp_path)
    assert len(bs_gp.tracks) == 3
    assert [n.pitch for n in bs_gp.tracks[1].notes] == [64, 67, 69, 72]


def test_lead_avoids_low_strings_and_vocal_sax_harmonica_export(tmp_path: Path) -> None:
    """Verify Lead Guitar avoids strings 5-6 (accepting higher frets on strings 1-4) and Vocal exports Sax/Harmonica concert pitch."""
    import zipfile
    from band_tab_ai.fretboard import solve_track_fingering

    grid = _make_sample_grid(bpm=140.0, total_bars=2)
    # Mid-register melody (F#3=54, A3=57, B3=59, C#4=61, E4=64, F#4=66, A4=69) — all playable on strings 1-4!
    pitches = [54, 57, 59, 61, 64, 66, 69, 66]
    lead = TrackScore(
        name="Lead",
        role="lead_guitar",
        midi_program=29,
        tuning=list(STANDARD_GUITAR_TUNING),
        notes=[
            NoteEvent(start_sec=i * 0.25, end_sec=(i + 1) * 0.25, pitch=p, bar=1, beat_pos=i * 0.5, duration_beats=0.5)
            for i, p in enumerate(pitches)
        ],
    )
    solved, rep = solve_track_fingering(lead, preserve_all_notes=True, bpm=140.0)
    assert rep["zero_drop"] is True
    assert all((n.string or 6) <= 4 for n in solved.notes), f"Lead leaked onto strings 5-6: {[(n.pitch, n.string, n.fret) for n in solved.notes]}"

    for prog, expected_path in [(65, "Wind/Saxophones/Alto Sax"), (22, "Wind/Harmonica/Harmonica")]:
        voc = TrackScore(
            name="Vocal",
            role="vocal",
            midi_program=prog,
            tuning=[],
            notes=[NoteEvent(start_sec=0.0, end_sec=0.5, pitch=69, bar=1, beat_pos=0.0, duration_beats=1.0)],
        )
        score = BandScore(title="Vocal Timbre", artist="Test", source_audio="x.wav", grid=grid, tracks=[voc, solved])
        out_gp = tmp_path / f"voc_{prog}.gp"
        write_band_gp(score, out_gp)
        with zipfile.ZipFile(out_gp, "r") as zf:
            xml_text = zf.read("Content/score.gpif").decode("utf-8")
        assert f"<Program>{prog}</Program>" in xml_text
        assert expected_path in xml_text
        assert "<Chromatic>0</Chromatic>" in xml_text


def test_caged_5box_prevents_midphrase_fret_spike() -> None:
    """Verify CAGED 5-box DP locks an octave/arpeggio lead phrase into one compact box with 0 rapid jumps >6f."""
    from band_tab_ai.fretboard import get_caged_boxes, solve_track_fingering
    from band_tab_ai.schema import KeySegment

    boxes = get_caged_boxes("C", "major", tuning=STANDARD_GUITAR_TUNING, capo=0)
    labels = [b["label"] for b in boxes]
    assert "G-shape [5-8]" in labels and "E-shape [7-10]" in labels

    # Two-bar C-major lead phrase with octave leaps C5<->C4 followed by scalar climb G4-A4-B4-C5
    # Previously triggered an unidiomatic s4f10 -> s3f17 -> s4f10 lunge!
    events = [
        # Bar 1: C5, G4, C5, C4, C5, C4
        (1, 0.0, 0.5, 72),
        (1, 0.5, 0.5, 67),
        (1, 1.0, 1.0, 72),
        (1, 2.0, 0.5, 60),
        (1, 2.5, 0.5, 72),
        (1, 3.0, 1.0, 60),
        # Bar 2: G4, A4, B4, C5
        (2, 0.0, 1.0, 67),
        (2, 1.0, 1.0, 69),
        (2, 2.0, 1.0, 71),
        (2, 3.0, 1.0, 72),
    ]
    bpm = 135.0
    beat_sec = 60.0 / bpm
    lead = TrackScore(
        name="Lead",
        role="lead_guitar",
        midi_program=29,
        tuning=list(STANDARD_GUITAR_TUNING),
        notes=[
            NoteEvent(
                start_sec=((b - 1) * 4.0 + bp) * beat_sec,
                end_sec=((b - 1) * 4.0 + bp + dur) * beat_sec,
                pitch=p,
                bar=b,
                beat_pos=bp,
                duration_beats=dur,
            )
            for b, bp, dur, p in events
        ],
    )
    solved, rep = solve_track_fingering(
        lead,
        preserve_all_notes=True,
        bpm=bpm,
        key_map=[KeySegment(start_bar=1, end_bar=2, key_root="C", mode="major")],
    )
    assert rep["zero_drop"] is True
    assert rep["unplayable_voicing_count"] == 0
    assert rep["rapid_jump_gt6_count"] == 0
    assert rep["position_box_stay_pct"] == 100.0
    assert rep["in_box_transition_pct"] == 100.0
    frets = [n.fret or 0 for n in solved.notes]
    strings = [n.string or 6 for n in solved.notes]
    assert max(frets) <= 10 and min(frets) >= 5, f"Expected compact CAGED box 5..10, got frets={frets}"
    assert max(strings) <= 4, f"Lead should stay on strings 1-4, got strings={strings}"


def test_lrc_alignment_and_vocal_cqt_pack(tmp_path: Path) -> None:
    """Verify optional .lrc bar alignment and isolated Vocal CQT spectrogram rendering."""
    import soundfile as sf
    from band_tab_ai.microscope import align_lrc_to_bars, render_vocal_cqt_pack

    grid = _make_sample_grid(bpm=120.0, total_bars=4)
    lrc = tmp_path / "sample.lrc"
    lrc.write_text("[offset:0]\n[00:02.00]Line One\n[00:04.50]Line Two\n", encoding="utf-8")
    res = align_lrc_to_bars(lrc, grid, out_txt=tmp_path / "lyrics_bars.txt")
    assert res["line_count"] == 2
    assert res["vocal_bars"] == [2, 3]
    assert (tmp_path / "lyrics_bars.txt").exists()

    sr = 22050
    t = np.linspace(0, 8.0, 8 * sr, endpoint=False, dtype=np.float32)
    voc = 0.25 * np.sin(2 * np.pi * 440.0 * t) + 0.15 * np.sin(2 * np.pi * 554.37 * t)  # 2-voice harmony A4+C#5
    voc_wav = tmp_path / "vocals.wav"
    sf.write(str(voc_wav), voc, sr)

    vpack = render_vocal_cqt_pack(voc_wav, grid, out_dir=tmp_path / "voc_pack", bars_per_image=4, lyrics_by_bar=res["lyrics_by_bar"])
    assert vpack["vocal_png_count"] == 1
    assert Path(vpack["vocal_pngs"][0]).exists()


