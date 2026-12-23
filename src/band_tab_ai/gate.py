"""
V0.9 Low-False-Positive Quality Gate (`band-tab-ai gate`):
Runs objective P0 blockers (UTF-8 GPIF XML integrity, zero unplayable voicings, zero impossible
hand shifts, valid technique physics, J-Rock harmony & clash checks) and CAGED ergonomic P1
guardrails (`rapid_jump_gt6_pct`, `position_box_stay_pct`).

Audio-referenced CQT / slot metrics (`lead_exact_cqt_mean_pct`, `missing_rate_pct`, `extra_rate_pct`,
`onset_f1_pct`, `bass_root_align_pct`) are reported as non-blocking advisory diagnostics by default
(`enforce_audio_heuristics=False`) so noisy DSP peak-picking never triggers false FAILs on clean,
ear-verified LLM transcriptions. Pass `--strict-audio` (or set `enforce_audio_heuristics=True`)
if you want heuristic audio metrics enforced as hard blockers.
"""
from __future__ import annotations

import json
import tempfile
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from pydantic import BaseModel

from .audition import run_audition
from .fretboard import audit_track_biomechanics
from .gp_writer import write_band_gp
from .microscope import audit_band_score, validate_gp_file
from .rhythm import review_location
from .schema import BandScore, KeySegment


class GateThresholds(BaseModel):
    """Tunable acceptance thresholds (balanced defaults; calibrate freely via JSON/CLI)."""

    # P0 Blockers
    require_valid_gp_xml: bool = True
    require_zero_unplayable_voicings: bool = True
    require_zero_impossible_transitions: bool = True
    require_valid_techniques: bool = True
    require_zero_unexplained_non_diatonic: bool = True
    require_zero_unexpected_clashes: bool = True

    # Playability span geometry
    max_fret_span: int = 4
    high_fret_max_span: int = 5

    # P1 Ergonomic Guardrails (always enforced on string tracks)
    max_rapid_jump_pct: float = 2.0
    min_position_box_stay_pct: float = 85.0

    # P1 Advisory Audio Heuristics (reported for diagnosis; non-blocking unless enforce_audio_heuristics=True)
    enforce_audio_heuristics: bool = False
    min_lead_cqt_mean_pct: float = 85.0
    max_missing_rate_pct: float = 12.0
    max_extra_rate_pct: float = 10.0
    min_onset_f1_pct: float = 70.0
    min_bass_root_align_pct: float = 90.0


def _compute_bass_root_alignment(score: BandScore, bass_wav: Path) -> float | None:
    """Measure % of active bars where the Bass track's downbeat/dominant pitch class matches isolated bass.wav."""
    bass_track = next((t for t in score.tracks if t.role == "bass"), None)
    if not bass_track or not bass_track.notes or not bass_wav.exists():
        return None

    yb, sr = sf.read(str(bass_wav), always_2d=True)
    mono = np.mean(yb, axis=1).astype(np.float32)
    hop = 512
    Cb = np.abs(librosa.cqt(mono, sr=sr, hop_length=hop, fmin=float(librosa.midi_to_hz(28)), n_bins=24, bins_per_octave=12))
    tb = librosa.frames_to_time(np.arange(Cb.shape[1]), sr=sr, hop_length=hop)

    notes_by_bar: dict[int, list[int]] = defaultdict(list)
    for n in bass_track.notes:
        if n.bar:
            notes_by_bar[n.bar].append(n.pitch % 12)

    checked = 0
    matched = 0
    for bm in score.grid.bars:
        pcs = notes_by_bar.get(bm.bar_num)
        if not pcs:
            continue
        idx = np.where((tb >= bm.start_sec + 0.04) & (tb < bm.end_sec - 0.04))[0]
        if not len(idx):
            continue
        v = np.mean(Cb[:, idx], axis=1)
        if float(np.max(v)) < 0.15:
            continue
        checked += 1
        ref_pc = (28 + int(np.argmax(v))) % 12
        # Check if detected bass fundamental appears in the bar's bass notes
        if ref_pc in set(pcs):
            matched += 1

    if checked == 0:
        return None
    return round(100.0 * matched / checked, 1)


def _check_score_structural_integrity(score: BandScore, gp_file: Path | None = None) -> tuple[bool, list[str]]:
    """Verify bar bounds, fret bounds (0..24), zero same-beat string collisions, and valid UTF-8 GPIF XML."""
    issues: list[str] = []
    total_bars = len(score.grid.bars) if score.grid.bars else score.grid.total_bars
    if not score.tracks:
        issues.append("Score has zero tracks.")

    for t in score.tracks:
        if t.is_percussion or t.role in ("keyboard", "vocal"):
            continue
        seen_slot_str: set[tuple[int, int, int]] = set()
        for n in t.notes:
            if n.bar is None or not (1 <= n.bar <= total_bars):
                issues.append(f"[{t.name}] Note out of bar bounds: bar={n.bar}")
                continue
            if n.fret is not None and not (0 <= n.fret <= 24):
                issues.append(f"[{t.name}] Bar {n.bar}: invalid fret={n.fret}")
            if n.string is not None:
                key = (n.bar, int(round((n.beat_pos or 0.0) * 24)), n.string)
                if key in seen_slot_str:
                    issues.append(f"[{t.name}] Bar {n.bar} beat {round((n.beat_pos or 0.0) + 1.0, 2)}: duplicate string {n.string}")
                seen_slot_str.add(key)

    # Validate compiled UTF-8 .gp archive (either provided file or in-memory temp compile)
    try:
        if gp_file and gp_file.exists():
            validate_gp_file(gp_file)
        else:
            with tempfile.TemporaryDirectory() as td:
                tmp_gp = Path(td) / "gate_check.gp"
                write_band_gp(score, tmp_gp)
                validate_gp_file(tmp_gp)
    except Exception as exc:
        issues.append(f"GPIF XML validation failed: {exc}")

    return len(issues) == 0, issues


def run_quality_gate(
    score: BandScore,
    work_dir: str | Path | None = None,
    gp_file: str | Path | None = None,
    thresholds: GateThresholds | None = None,
    key_root: str = "C",
    mode: str = "major",
    key_map: list[KeySegment] | None = None,
    lead_channel: str = "auto",
) -> dict:
    """
    Execute the complete V0.8 P0 + P1 Hard Acceptance Gate on a `BandScore`.
    Returns a structured JSON-serializable report with `status` ("PASS" | "FAIL") and `fix_list`.
    """
    th = thresholds or GateThresholds()
    wdir = Path(work_dir).resolve() if work_dir else None
    gp_path = Path(gp_file).resolve() if gp_file else None

    # Auto-load key_map.json from work_dir if not passed explicitly
    eff_key_map = key_map or score.key_map
    if not eff_key_map and wdir and (wdir / "key_map.json").exists():
        try:
            raw_km = json.loads((wdir / "key_map.json").read_text(encoding="utf-8"))
            eff_key_map = [KeySegment.model_validate(item) for item in raw_km]
        except Exception:
            eff_key_map = []

    p0_blockers: list[dict] = []
    p1_metrics: list[dict] = []
    fix_list: list[dict] = []

    # --- P0.1: Structural & UTF-8 GPIF XML Integrity ---
    struct_ok, struct_issues = _check_score_structural_integrity(score, gp_file=gp_path)
    p0_blockers.append({
        "id": "gp_xml_and_structure",
        "enforced": th.require_valid_gp_xml,
        "passed": struct_ok,
        "value": len(struct_issues),
        "detail": "OK" if struct_ok else "; ".join(struct_issues[:5]),
    })
    for iss in struct_issues[:10]:
        fix_list.append({"severity": "P0", "category": "structure", "detail": iss})

    # --- P0.2 / P0.3 / P0.4: Biomechanical Playability, Millisecond Transitions & Technique Validity ---
    bio_by_track: dict[str, dict] = {}
    total_unplayable = 0
    total_bad_trans = 0
    total_tech_viol = 0
    worst_rapid_jump = 0.0
    worst_box_stay = 100.0
    has_string_track = False

    for t in score.tracks:
        if t.is_percussion or t.role in ("keyboard", "vocal") or not t.notes:
            continue
        has_string_track = True
        bio = audit_track_biomechanics(
            t,
            bpm=score.grid.bpm,
            max_span=th.max_fret_span,
            high_fret_max_span=th.high_fret_max_span,
        )
        bio_by_track[t.name] = bio
        total_unplayable += bio["unplayable_voicing_count"]
        total_bad_trans += bio["impossible_transition_count"]
        total_tech_viol += bio["technique_violation_count"]
        worst_rapid_jump = max(worst_rapid_jump, float(bio["rapid_jump_gt6_pct"]))
        worst_box_stay = min(worst_box_stay, float(bio["position_box_stay_pct"]))

        for u in bio["unplayable_voicings"][:8]:
            fix_list.append({
                "severity": "P0",
                "category": "unplayable_voicing",
                "track": t.name,
                "bar": u["bar"],
                "beat": u["beat"],
                "detail": f"Voicing {u['voicing']} rejected: {u['reason']}",
            })
        for tr in bio["impossible_transitions"][:8]:
            fix_list.append({
                "severity": "P0",
                "category": "impossible_hand_shift",
                "track": t.name,
                "bar": tr["bar"],
                "beat": tr["beat"],
                "detail": f"Fret {tr['from_anchor']}->{tr['to_anchor']} ({tr['travel_mm']}mm) needs {tr['required_ms']}ms > {tr['dt_ms']}ms available",
            })
        for tv in bio["technique_violations"][:8]:
            fix_list.append({
                "severity": "P0",
                "category": "technique_invalid",
                "track": t.name,
                "bar": tv["bar"],
                "beat": tv["beat"],
                "detail": f"{tv['issue']} ({tv})",
            })

    p0_blockers.append({
        "id": "zero_unplayable_voicings",
        "enforced": th.require_zero_unplayable_voicings,
        "passed": total_unplayable == 0,
        "value": total_unplayable,
        "detail": "0 unplayable voicings" if total_unplayable == 0 else f"{total_unplayable} voicings exceed human 4-finger/span geometry",
    })
    p0_blockers.append({
        "id": "zero_impossible_transitions",
        "enforced": th.require_zero_impossible_transitions,
        "passed": total_bad_trans == 0,
        "value": total_bad_trans,
        "detail": "All hand shifts feasible in ms" if total_bad_trans == 0 else f"{total_bad_trans} hand shifts exceed millisecond speed limit",
    })
    p0_blockers.append({
        "id": "technique_physical_validity",
        "enforced": th.require_valid_techniques,
        "passed": total_tech_viol == 0,
        "value": total_tech_viol,
        "detail": "All bends/H-P/slides valid" if total_tech_viol == 0 else f"{total_tech_viol} technique physics violations",
    })

    # --- P0.5 / P0.6: J-Rock Smart Harmony & Half-Step Clash Audit ---
    pan_dir = (wdir / "pan_stems") if wdir and (wdir / "pan_stems").exists() else None
    audit_rep = audit_band_score(
        score=score,
        key_root=key_root,
        mode=mode,
        pan_stems_dir=pan_dir,
        key_map=eff_key_map,
        lead_channel=lead_channel,
    )
    jrock_cls = audit_rep["jrock_harmony_audit"]
    unexp_n = int(jrock_cls["unexplained_count"])
    clash_n = int(audit_rep["half_step_clash_bar_count"])

    p0_blockers.append({
        "id": "zero_unexplained_non_diatonic",
        "enforced": th.require_zero_unexplained_non_diatonic,
        "passed": unexp_n == 0,
        "value": unexp_n,
        "detail": (
            f"0 unexplained ({jrock_cls['legitimate_count']} legitimate J-Rock chromatic/borrowed notes whitelisted)"
            if unexp_n == 0
            else f"{unexp_n} unexplained non-diatonic Lead notes ({jrock_cls['harmonic_ghost_count']} harmonic ghost suspects)"
        ),
    })
    for u in jrock_cls["unexplained"][:10]:
        fix_list.append({
            "severity": "P0",
            "category": "unexplained_non_diatonic",
            "bar": u["bar"],
            "beat": u["beat"],
            "detail": f"{u['note']} outside {u['local_key']} ({u['reason']})",
        })

    p0_blockers.append({
        "id": "zero_unexpected_clashes",
        "enforced": th.require_zero_unexpected_clashes,
        "passed": clash_n == 0,
        "value": clash_n,
        "detail": "0 Lead/Rhythm minor-2nd clash bars" if clash_n == 0 else f"{clash_n} bars with Lead-vs-Rhythm half-step clashes",
    })
    for b_num, pairs in list(audit_rep["half_step_clash_bars"].items())[:8]:
        fix_list.append({
            "severity": "P0",
            "category": "half_step_clash",
            "bar": b_num,
            "beat": 1.0,
            "detail": f"Clashes: {', '.join(pairs[:4])}",
        })

    # --- P1 Ergonomics Metrics (enforced) ---
    if has_string_track:
        p1_metrics.append({
            "id": "rapid_jump_gt6_pct",
            "enforced": True,
            "passed": worst_rapid_jump <= th.max_rapid_jump_pct,
            "value": worst_rapid_jump,
            "threshold": f"<= {th.max_rapid_jump_pct}%",
            "detail": "Worst track rapid jump (>6f in <=1 beat, excluding slides)",
        })
        p1_metrics.append({
            "id": "position_box_stay_pct",
            "enforced": True,
            "passed": worst_box_stay >= th.min_position_box_stay_pct,
            "value": worst_box_stay,
            "threshold": f">= {th.min_position_box_stay_pct}%",
            "detail": "Worst track consecutive-note 4-fret CAGED box retention",
        })

    # --- P1 Audio-Referenced Metrics (advisory by default; enforced when th.enforce_audio_heuristics=True) ---
    audition_rep = None
    if wdir and ((wdir / "pan_stems").is_dir() or (wdir / "stems").is_dir()):
        audition_rep = run_audition(
            score=score,
            work_dir=wdir,
            top_k_windows=3,
            window_bars=4,
            lead_channel=lead_channel,
        )
        for item in audition_rep["rhythm_audit"]:
            f1 = item.get("onset_f1_pct")
            if f1 is None:
                continue
            names = ", ".join(item["tracks"])
            p1_metrics.append({
                "id": f"rhythm_{Path(item['stem']).stem}_onset_f1_pct",
                "enforced": th.enforce_audio_heuristics,
                "passed": f1 >= th.min_onset_f1_pct,
                "value": f1,
                "threshold": f">= {th.min_onset_f1_pct}%",
                "detail": f"{names}: {item['matched_attacks']} matched attacks, {len(item['differences'])} bars to review",
            })
            below_threshold = f1 < th.min_onset_f1_pct
            if (below_threshold or item["recurring"]) and item["differences"]:
                bar, beat = review_location(item)
                detail = "check attack times and ties in audition_report.json"
                if item["recurring"]:
                    issue = item["recurring"][0]
                    detail = (f"{issue['kind']} attack at sixteenth {issue['sixteenth']} "
                              f"in {len(issue['bars'])} bars with the same written rhythm")
                fix_list.append({
                    "severity": "P1" if below_threshold and th.enforce_audio_heuristics else "INFO",
                    "category": "rhythm", "bar": bar, "beat": beat,
                    "detail": f"{names}: {detail}",
                })
        # Lead CQT exact-pitch hit ratio from audit overlays (or audition mean cosine)
        cqt_hits = [v["hit_ratio_pct"] for v in audit_rep.get("lead_cqt_hits", {}).values() if v.get("note_count", 0) > 0]
        lead_cqt_val = round(float(np.mean(cqt_hits)), 1) if cqt_hits else audition_rep.get("mean_lead_exact_cqt_pct")
        if lead_cqt_val is not None:
            p1_metrics.append({
                "id": "lead_exact_cqt_mean_pct",
                "enforced": th.enforce_audio_heuristics,
                "passed": lead_cqt_val >= th.min_lead_cqt_mean_pct,
                "value": lead_cqt_val,
                "threshold": f">= {th.min_lead_cqt_mean_pct}%",
                "detail": f"Lead-only exact-pitch CQT alignment ({audit_rep['lead_channel']})",
            })

        gsm = audition_rep.get("global_slot_metrics")
        if gsm and gsm.get("active_orig_slots", 0) > 0:
            p1_metrics.append({
                "id": "missing_rate_pct",
                "enforced": th.enforce_audio_heuristics,
                "passed": gsm["missing_rate_pct"] <= th.max_missing_rate_pct,
                "value": gsm["missing_rate_pct"],
                "threshold": f"<= {th.max_missing_rate_pct}%",
                "detail": f"{gsm['missing_slots']}/{gsm['active_orig_slots']} active 8th-note slots missed",
            })
            p1_metrics.append({
                "id": "extra_rate_pct",
                "enforced": th.enforce_audio_heuristics,
                "passed": gsm["extra_rate_pct"] <= th.max_extra_rate_pct,
                "value": gsm["extra_rate_pct"],
                "threshold": f"<= {th.max_extra_rate_pct}%",
                "detail": f"{gsm['extra_slots']}/{gsm['active_synth_slots']} synth 8th-note slots extra/wrong",
            })
            p1_metrics.append({
                "id": "onset_f1_pct",
                "enforced": th.enforce_audio_heuristics,
                "passed": gsm["onset_f1_pct"] >= th.min_onset_f1_pct,
                "value": gsm["onset_f1_pct"],
                "threshold": f">= {th.min_onset_f1_pct}%",
                "detail": "Synthesized vs isolated stem onset timing F1 (+-65ms)",
            })

        bass_wav = wdir / "stems" / "bass.wav"
        bass_align = _compute_bass_root_alignment(score, bass_wav)
        if bass_align is not None:
            p1_metrics.append({
                "id": "bass_root_align_pct",
                "enforced": th.enforce_audio_heuristics,
                "passed": bass_align >= th.min_bass_root_align_pct,
                "value": bass_align,
                "threshold": f">= {th.min_bass_root_align_pct}%",
                "detail": "Bass track pitch class alignment with isolated bass.wav",
            })

    p0_passed = all((b["passed"] or not b["enforced"]) for b in p0_blockers)
    p1_passed = all((m["passed"] or not m.get("enforced", True)) for m in p1_metrics)
    overall_pass = p0_passed and p1_passed

    report = {
        "status": "PASS" if overall_pass else "FAIL",
        "p0_passed": p0_passed,
        "p1_passed": p1_passed,
        "thresholds": th.model_dump(),
        "p0_blockers": p0_blockers,
        "p1_metrics": p1_metrics,
        "fix_list": fix_list,
        "biomechanics_by_track": bio_by_track,
        "harmony_summary": {
            "key": audit_rep["key"],
            "lead_channel": audit_rep["lead_channel"],
            "legitimate_chromatic_count": jrock_cls["legitimate_count"],
            "unexplained_count": jrock_cls["unexplained_count"],
            "harmonic_ghost_count": jrock_cls["harmonic_ghost_count"],
        },
    }
    if wdir:
        (wdir / "gate_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
