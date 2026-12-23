from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from .articulation import articulate_band_score, detect_lead_expressive_techniques, rearticulate_rhythm_strums
from .audition import run_audition
from .evaluator import evaluate_against_reference_gp, evaluate_self_audio_loop
from .fretboard import (
    detect_best_guitar_tuning,
    solve_track_fingering,
    solve_track_fretboard,
    suggest_best_capo,
)
from .gate import GateThresholds, run_quality_gate
from .gp5_writer import write_band_gp5
from .gp_writer import write_band_gp
from .harness_setup import SUPPORTED_HARNESSES, install_harness_pack
from .importer import import_external_score
from .microscope import (
    audit_band_score,
    ensure_44k_wav,
    extract_clean_drums_track,
    render_pure_lead_pack,
    render_zoom_microscope,
    validate_gp_file,
)
from .models_setup import download_all_models
from .paths import (
    get_beat_this_ckpt,
    get_default_work_dir,
    get_models_dir,
    get_roformer_dir,
    get_yourmt3_ckpt,
)
from .rhythm import audit_rhythm, rhythm_reference
from .schema import BandScore, KeySegment, NAMED_GUITAR_TUNINGS, save_json
from .separate import DEFAULT_ROFORMER_MODEL, separate_song
from .techniques import analyze_guitar_techniques_with_gemini
from .transcribe import estimate_beat_grid, transcribe_all_stems

app = typer.Typer(
    help="band-tab-ai v0.9: Streamlined Agent-Native Band Score Transcriber (.gp) with Stem Separation, Guitar & Vocal CQT Microscope, Optional LRC Alignment, CAGED 5-Box Biomechanical Fingering & Quality Gate"
)
console = Console()


def _write_score_file(band_score: BandScore, out_path: Path) -> Path:
    if out_path.suffix.lower() == ".gp5":
        return write_band_gp5(band_score, out_path)
    return write_band_gp(band_score, out_path)


@app.command("setup")
def setup_models(
    models_dir: Optional[Path] = typer.Option(None, "--models-dir", help="Custom directory to store model weights (~1.34 GB)"),
    force: bool = typer.Option(False, "--force", help="Re-download existing checkpoints"),
) -> None:
    """Download required open-source checkpoints (BS-RoFormer-SW, beat_this, YourMT3+)."""
    root = download_all_models(models_dir=models_dir, force=force)
    console.print(f"[bold green]All models ready in:[/bold green] {root}")


@app.command("inspect")
def inspect_song(
    audio: Path = typer.Argument(..., exists=True, help="Input song audio (.flac/.wav/.mp3/.ogg)"),
    work_dir: Optional[Path] = typer.Option(None, "--work-dir", "-w", help="Output workspace for stems, beat grid & CQT microscope pack"),
    lrc: Optional[Path] = typer.Option(None, "--lrc", help="Optional .lrc lyrics file to align onto beat-grid bars for vocal transcription"),
    bars_per_image: int = typer.Option(8, "--bars-per-image", help="Bars rendered per guitar CQT PNG"),
    channels: str = typer.Option("auto", "--channels", help="Microscope channels: auto (adaptive Center vs 3-ch L/C/R), all, or center"),
    extract_drums: bool = typer.Option(True, "--drums/--no-drums", help="Auto-extract clean quantized GP7 Drums track (drums_clean.json) from isolated drums.wav"),
    bpm: Optional[float] = typer.Option(None, "--bpm", help="Optional fixed BPM override"),
    force: bool = typer.Option(False, "--force", help="Force rerun cached separation & beat grid"),
) -> None:
    """
    Step 1: Two-stage stem separation (6-stem BS-RoFormer + stereo guitar L/C/R pan split),
    beat_this grid, HMM key map, guitar + vocal CQT spectrograms, optional LRC bar alignment & clean Drums track.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    work = (work_dir or get_default_work_dir(audio.stem)).resolve()
    work.mkdir(parents=True, exist_ok=True)

    console.rule("[bold cyan]1/4 Audio Normalization (44.1 kHz 24-bit WAV) & 6-Stem BS-RoFormer[/bold cyan]")
    wav_44k = ensure_44k_wav(audio, work / f"{audio.stem}_44k.wav")
    sep = separate_song(
        input_audio=wav_44k,
        work_dir=work,
        model_dir=get_roformer_dir(),
        model_name=DEFAULT_ROFORMER_MODEL,
        force=force,
    )
    console.print(
        f"Duration: [green]{sep.duration_sec}s[/green] | Side/Mid: [cyan]{sep.guitar_stereo.side_to_mid_ratio}[/cyan] | "
        f"Dual Guitar: [bold]{sep.guitar_stereo.dual_guitar_detected}[/bold]"
    )

    console.rule("[bold cyan]2/4 Variable-Meter Beat Grid (beat_this)[/bold cyan]")
    grid_path = work / "beat_grid.json"
    if grid_path.exists() and not force:
        from .schema import BeatGrid
        grid = BeatGrid.model_validate_json(grid_path.read_text(encoding="utf-8"))
    else:
        grid = estimate_beat_grid(
            drums_wav=Path(sep.stems["drums"]),
            full_audio_wav=wav_44k,
            bpm_override=bpm,
            beat_this_ckpt=get_beat_this_ckpt(),
        )
        save_json(grid, grid_path)
    console.print(f"Grid: [bold green]{grid.bpm} BPM[/bold green] | {grid.total_bars} bars | first_db={grid.first_downbeat_sec}s")

    console.rule("[bold cyan]3/4 Second-Stage Guitar Pan Split, Key-Map, Bleed/Diff Scan & Full-Range (E2-E5) Microscope[/bold cyan]")
    pack = render_pure_lead_pack(
        work_dir=work,
        bars_per_image=bars_per_image,
        channels=channels,
        source_audio_wav=wav_44k,
        lrc_path=lrc,
    )
    (work / "microscope_manifest.json").write_text(json.dumps(pack, indent=2, ensure_ascii=False), encoding="utf-8")
    timing_path = work / "rhythm_reference.json"
    timing_path.write_text(json.dumps(rhythm_reference(work, grid.bars), indent=2), encoding="utf-8")
    console.print(f"  • Stem attacks and sounding sixteenths: {timing_path}")

    console.print(
        f"  • Pan RMS (L / C / R): [cyan]{pack['pan_info']['rms_L']} / {pack['pan_info']['rms_C']} / {pack['pan_info']['rms_R']}[/cyan] "
        f"| Bound Lead Channel: [bold yellow]{pack['recommended_lead_channel']}[/bold yellow]"
    )
    km_str = ", ".join(f"B{k['start_bar']}-{k['end_bar']}:{k['key_root']} {k['mode']}" for k in pack["key_map"])
    console.print(f"  • Dynamic Key Map (HMM): [bold magenta]{km_str}[/bold magenta]")
    trec = pack["tuning_recommendation"]
    console.print(f"  • Pre-Transcription Tuning/Capo Hint: [yellow]{trec['recommended_tuning']}[/yellow] (Capo {trec['recommended_capo']})")
    cc = pack["click_check"]
    console.print(f"  • Grid Click-Check: [cyan]{cc['downbeat_alignment_pct']}%[/cyan] ({cc['status']}) -> {cc['click_mp3'] or cc['click_wav']}")
    if pack["vocal_bleed_bars"]:
        console.print(f"  • Vocal Bleed Warning Bars ({len(pack['vocal_bleed_bars'])}): [yellow]{pack['vocal_bleed_bars'][:16]}[/yellow]")
    diff_warns = [d for d in pack["section_differences"] if d["differing_bars"]]
    if diff_warns:
        console.print(f"  • Section Diff Alerts ({len(diff_warns)} repeated pairs have non-identical bars — do NOT blind copy-paste!)")
    for sname, sinfo in pack["stem_presence"].items():
        console.print(f"  • Stem scan [{sname}]: full_rms={sinfo['full_rms']} | active={sinfo['active_windows'] or 'none'}")
    console.print(f"  • Pure-Lead CQT+F0 PNGs ({pack['png_count']}): [green]{work / 'microscope_pack'}[/green]")
    if pack.get("vocal_png_count"):
        console.print(f"  • Isolated Vocal CQT PNGs ({pack['vocal_png_count']}): [green]{work / 'microscope_pack'}[/green]")
    if pack.get("lyrics_bars_txt"):
        console.print(f"  • LRC Lyrics Aligned to Bars: [green]{pack['lyrics_bars_txt']}[/green]")
    console.print(f"  • Bass Roots Table: [green]{pack['bass_roots_txt']}[/green]")
    console.print(f"  • Pure-Lead Ridges: [green]{pack['pure_lead_ridges_txt']}[/green]")

    console.rule("[bold cyan]4/4 Isolated Drums Clean Track Extraction[/bold cyan]")
    yourmt3_ckpt = get_yourmt3_ckpt()
    if extract_drums and yourmt3_ckpt.exists():
        drums_track = extract_clean_drums_track(
            drums_wav=Path(sep.stems["drums"]),
            grid=grid,
            out_json=work / "drums_clean.json",
            checkpoint_path=yourmt3_ckpt,
            force=force,
        )
        console.print(f"  • Ready-to-import Drums track: [bold green]{work / 'drums_clean.json'}[/bold green] ({len(drums_track.notes)} clean hits)")
    else:
        console.print("  • Skipped isolated drums extraction (use --drums with YourMT3+ checkpoint installed).")


@app.command("import")
def import_score_cmd(
    score_file: Path = typer.Argument(..., exists=True, help="External score file (.mid, .midi, .musicxml, .mxl, .gp5, .gp)"),
    out_json: Optional[Path] = typer.Option(None, "--out", "-o", help="Output band_score.json path"),
    solve_fingering_opt: bool = typer.Option(False, "--solve-fingering", help="Run Zero-Drop 648mm biomechanical fingering immediately on import"),
    compile_gp: Optional[Path] = typer.Option(None, "--compile-gp", help="Optional native UTF-8 .gp output path to compile immediately"),
) -> None:
    """
    Universal External Score Importer: bring MIDI / MusicXML / GP5 / GP scores from any frontier model
    (e.g. Astra, DAWs, or tabs) into BandScore JSON for Zero-Drop biomechanical fingering, audit, gate & native .gp export.
    """
    bs = import_external_score(score_file)
    if solve_fingering_opt:
        bs.tracks = [solve_track_fingering(t, bs.sections, preserve_all_notes=True, bpm=bs.grid.bpm, key_map=bs.key_map)[0] for t in bs.tracks]

    target_json = (out_json or score_file.with_name(f"{score_file.stem}_band_score.json")).resolve()
    save_json(bs, target_json)
    console.print(
        f"[bold green]Imported {score_file.suffix.lower()} ->[/bold green] {target_json} "
        f"({bs.grid.bpm} BPM | {bs.grid.total_bars} bars | {len(bs.tracks)} tracks)"
    )
    for t in bs.tracks:
        console.print(f"  • {t.name} [{t.role}]: {len(t.notes)} notes")

    if compile_gp:
        out_gp = write_band_gp(bs, compile_gp.resolve())
        v = validate_gp_file(out_gp)
        console.print(f"[bold green]Compiled native .gp:[/bold green] {out_gp} ({v['master_bars']} bars, {v['notes']} notes)")


@app.command("init-harness")
def init_harness(
    harness: str = typer.Argument(..., help=f"Target AI Harness: {', '.join(SUPPORTED_HARNESSES)}"),
    target_dir: Path = typer.Option(Path("."), "--target", "-t", help="Project or workspace directory to write harness skill/instructions into"),
) -> None:
    """Install a tailored Agent Skill & instruction pack for Antigravity, Claude Code, Codex, or DeepSeek Harness."""
    if harness.strip().lower() not in SUPPORTED_HARNESSES:
        console.print(f"[bold red]Unsupported harness:[/bold red] {harness}. Choose one of: {', '.join(SUPPORTED_HARNESSES)}")
        raise typer.Exit(code=1)
    written = install_harness_pack(harness, target_dir)
    console.print(f"[bold green]Installed '{harness}' harness pack:[/bold green]")
    for p in written:
        console.print(f"  • {p}")


@app.command("zoom")
def zoom_microscope(
    work_dir: Path = typer.Argument(..., exists=True, help="Workspace directory produced by `inspect`"),
    bars: str = typer.Option(..., "--bars", "-b", help="Bar range to zoom into, e.g. '59-62' or '12'"),
    channel: str = typer.Option("auto", "--channel", "-c", help="Target channel: auto, center, hard_l, hard_r, mixed"),
    subdiv: int = typer.Option(16, "--subdiv", "-s", help="Grid subdivision per bar: 16 (16th notes), 12 (8th triplets), or 8"),
    as_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON zoom table"),
) -> None:
    """
    On-Demand High-Resolution Zoom Microscope (2-4 bars): 16th-note / triplet grid, 5-cent F0 contour,
    high-freq pick-attack flux, and per-slot numeric table for fast solos, bends & chromatic runs.
    """
    if "-" in bars:
        p0, p1 = bars.split("-", 1)
        b0, b1 = int(p0.strip()), int(p1.strip())
    else:
        b0 = b1 = int(bars.strip())

    res = render_zoom_microscope(work_dir=work_dir, bar_start=b0, bar_end=b1, channel=channel, subdiv=subdiv)
    if as_json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return
    console.print(f"[bold green]Zoom Microscope ({res['bars']}, {res['lead_channel']}, 1/{res['subdiv']}):[/bold green]")
    console.print(f"  • PNG: [cyan]{res['zoom_png']}[/cyan]")
    console.print(f"  • Table ({res['active_slots']} active slots): [cyan]{res['zoom_table_txt']}[/cyan]")


@app.command("articulate")
def articulate_score(
    band_score_json: Path = typer.Argument(..., exists=True, help="Path to structured band_score.json"),
    work_dir: Optional[Path] = typer.Option(None, "--work-dir", "-w", help="Workspace containing stems/ and pan_stems/"),
    out_json: Optional[Path] = typer.Option(None, "--out", "-o", help="Optional output JSON path when --apply is set"),
    channel: str = typer.Option("auto", "--channel", "-c", help="Lead stem channel: auto, center, hard_l, hard_r, mixed"),
    confidence: float = typer.Option(0.85, "--confidence", help="Confidence threshold when --apply is enabled (0.55..0.95)"),
    merge_bends: bool = typer.Option(True, "--merge-bends/--no-merge-bends", help="Merge consecutive split 2-note bends when --apply is enabled"),
    apply_changes: bool = typer.Option(False, "--apply/--report-only", help="Read-only report by default (v0.9); pass --apply only if you explicitly want heuristic auto-tagging"),
    as_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON articulation report"),
) -> None:
    """
    Optional Read-Only Acoustic Articulation Inspector: measures F0 pitch contour hints for bends/slides/vibrato.
    Defaults to `--report-only` so heuristic DSP never spams false bends/slides onto ear-transcribed scores.
    """
    bs = BandScore.model_validate_json(band_score_json.read_text(encoding="utf-8"))
    wdir = (work_dir or band_score_json.parent).resolve()
    updated, report = articulate_band_score(
        score=bs,
        work_dir=wdir,
        lead_channel=channel,
        apply_confidence=confidence,
        merge_split_bends=merge_bends,
    )
    report["applied_to_file"] = bool(apply_changes)
    (wdir / "articulation_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    target: Path | None = None
    if apply_changes:
        target = (out_json or band_score_json).resolve()
        save_json(updated, target)

    if as_json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return
    mode_tag = "APPLIED" if apply_changes else "READ-ONLY HINT"
    console.rule(f"[bold cyan]Acoustic Articulation ({mode_tag} | {report['lead_channel']})[/bold cyan]")
    console.print(
        f"  • High-confidence hints (conf >= {confidence}): [bold green]{report['applied_count']}[/bold green] "
        f"(split-bend pairs: {report['merged_split_bends']}) | Medium hints: [yellow]{report['review_candidate_count']}[/yellow]"
    )
    if target is not None:
        console.print(f"  • Saved updated score: [green]{target}[/green]")
    else:
        console.print(f"  • Read-only report saved (score untouched): [cyan]{wdir / 'articulation_report.json'}[/cyan]")


@app.command("fingering")
def solve_fingering(
    band_score_json: Path = typer.Argument(..., exists=True, help="Path to structured band_score.json"),
    out_json: Optional[Path] = typer.Option(None, "--out", "-o", help="Optional output JSON path (defaults to overwriting input)"),
    preserve_all: bool = typer.Option(True, "--preserve-all/--allow-prune", help="Zero-Drop mode (default True: never delete notes!)"),
    max_span: int = typer.Option(4, "--max-span", help="Max fret span in low/mid neck (default 4)"),
    high_fret_span: int = typer.Option(5, "--high-fret-span", help="Max fret span above fret 12 (default 5)"),
    key_root: str = typer.Option("C", "--key", help="Fallback key root for CAGED boxes if key_map is absent"),
    mode: str = typer.Option("major", "--mode", help="Fallback scale mode for CAGED boxes: major or minor"),
    as_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON biomechanical & CAGED report"),
) -> None:
    """
    Step 3: CAGED 5-Box + Zero-Drop Biomechanical Fretboard Solver:
    Locks lead/rhythm phrases into canonical 4-fret CAGED boxes, keeps Lead Guitar off strings 5-6,
    and verifies 648mm fret geometry, 4-finger/barre ergonomics & millisecond shift feasibility.
    """
    bs = BandScore.model_validate_json(band_score_json.read_text(encoding="utf-8"))
    eff_key_map = bs.key_map or None
    km_file = band_score_json.parent / "key_map.json"
    if not eff_key_map and km_file.exists():
        try:
            eff_key_map = [KeySegment.model_validate(x) for x in json.loads(km_file.read_text(encoding="utf-8"))]
        except Exception:
            eff_key_map = None

    new_tracks = []
    reports = {}
    for t in bs.tracks:
        solved_t, rep = solve_track_fingering(
            t,
            sections=bs.sections,
            preserve_all_notes=preserve_all,
            bpm=bs.grid.bpm,
            max_span=max_span,
            high_fret_max_span=high_fret_span,
            key_map=eff_key_map,
            fallback_key_root=key_root,
            fallback_mode=mode,
        )
        new_tracks.append(solved_t)
        if not t.is_percussion and t.role not in ("keyboard", "vocal"):
            reports[t.name] = rep

    bs.tracks = new_tracks
    target = (out_json or band_score_json).resolve()
    save_json(bs, target)

    if as_json:
        print(json.dumps(reports, indent=2, ensure_ascii=False))
        return
    console.rule("[bold cyan]CAGED 5-Box + Zero-Drop Biomechanical Fingering Report[/bold cyan]")
    for tname, rep in reports.items():
        console.print(
            f"  • [bold]{tname}[/bold]: notes={rep['notes_in']}->{rep['notes_out']} (zero_drop={rep['zero_drop']}) | "
            f"unplayable={rep['unplayable_voicing_count']} | too_fast={rep['impossible_transition_count']} | "
            f"rapid_gt6={rep.get('rapid_jump_gt6_count', 0)} ({rep['rapid_jump_gt6_pct']}%) | "
            f"box_stay={rep['position_box_stay_pct']}% (in_box={rep.get('in_box_transition_pct', 100.0)}%)"
        )
        if rep.get("caged_boxes_used"):
            console.print(f"    [cyan]CAGED Boxes:[/cyan] {rep['caged_boxes_used']}")
        if rep.get("tuning_suggestions"):
            console.print(f"    [yellow]Hints:[/yellow] {rep['tuning_suggestions']}")
    console.print(f"  • Saved solved score: [green]{target}[/green]")


@app.command("gate")
def quality_gate(
    band_score_json: Path = typer.Argument(..., exists=True, help="Path to structured band_score.json"),
    work_dir: Optional[Path] = typer.Option(None, "--work-dir", "-w", help="Workspace containing stems/, pan_stems/, key_map.json"),
    gp_file: Optional[Path] = typer.Option(None, "--gp", help="Optional compiled .gp file to validate"),
    key_root: str = typer.Option("C", "--key", help="Fallback musical key root if key_map is absent"),
    mode: str = typer.Option("major", "--mode", help="Fallback scale mode: major or minor"),
    channel: str = typer.Option("auto", "--channel", "-c", help="Lead channel override: auto, center, hard_l, hard_r, mixed"),
    config: Optional[Path] = typer.Option(None, "--config", help="Optional JSON file overriding GateThresholds"),
    strict_audio: bool = typer.Option(False, "--strict-audio", help="Enforce CQT, slot and per-stem onset thresholds"),
    warn_only: bool = typer.Option(False, "--warn-only", help="Exit 0 even on FAIL (useful while calibrating thresholds)"),
    as_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON gate report"),
) -> None:
    """
    Step 4: Low-False-Positive Quality Gate (P0 Physical/Structural/Harmony Blockers + CAGED Ergonomics):
    Exits 0 on PASS, 1 on FAIL, with a prioritized bar-by-bar `fix_list`.
    """
    bs = BandScore.model_validate_json(band_score_json.read_text(encoding="utf-8"))
    wdir = (work_dir or band_score_json.parent).resolve()
    thresholds = (
        GateThresholds.model_validate_json(config.read_text(encoding="utf-8"))
        if config and config.exists()
        else GateThresholds()
    )
    if strict_audio:
        thresholds.enforce_audio_heuristics = True
    report = run_quality_gate(
        score=bs,
        work_dir=wdir if wdir.exists() else None,
        gp_file=gp_file,
        thresholds=thresholds,
        key_root=key_root,
        mode=mode,
        lead_channel=channel,
    )
    if as_json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        status_color = "bold green" if report["status"] == "PASS" else "bold red"
        console.rule(f"[{status_color}]Quality Gate: {report['status']}[/{status_color}]")
        for b in report["p0_blockers"]:
            mark = "[green]PASS[/green]" if b["passed"] else ("[yellow]WARN[/yellow]" if not b["enforced"] else "[red]FAIL[/red]")
            console.print(f"  [P0] {mark} {b['id']}: {b['detail']}")
        for m in report["p1_metrics"]:
            if not m.get("enforced", True):
                mark = "[cyan]INFO[/cyan]"
            else:
                mark = "[green]PASS[/green]" if m["passed"] else "[red]FAIL[/red]"
            console.print(f"  [P1] {mark} {m['id']}: {m['value']} (target {m['threshold']}) — {m['detail']}")
        if report["fix_list"]:
            console.print(f"\n  [bold yellow]Prioritized Fix List ({len(report['fix_list'])} items):[/bold yellow]")
            for item in report["fix_list"][:12]:
                loc = f"B{item['bar']}.{item['beat']}" if "bar" in item else "Global"
                console.print(f"    • [{item['severity']}][{item['category']}] {loc}: {item['detail']}")

    if report["status"] != "PASS" and not warn_only:
        raise typer.Exit(code=1)


def _print_rhythm(results: list[dict]) -> None:
    if not results:
        return
    table = Table(title="Rhythm by stem")
    for label in ("Tracks", "Reference", "Onset F1", "Missing / extra attacks", "Review bars (first 8)"):
        table.add_column(label)
    for item in results:
        names = ", ".join(item["tracks"])
        if item.get("skipped"):
            table.add_row(names, item["skipped"], "-", "-", "-")
            continue
        f1 = item["onset_f1_pct"]
        missing = item["detected_attacks"] - item["matched_attacks"]
        extra = item["score_attacks"] - item["matched_attacks"]
        if item["recurring"]:
            issue = item["recurring"][0]
            bars = ", ".join(map(str, issue["bars"][:8]))
            review = f"{issue['kind']} at sixteenth {issue['sixteenth']} in {bars}"
        else:
            review = ", ".join(str(d["bar"]) for d in item["differences"][:8])
        table.add_row(names, item["stem"], f"{f1}%" if f1 is not None else "-", f"{missing} / {extra}", review)
    console.print(table)


@app.command("audition")
def audition_score(
    band_score_json: Path = typer.Argument(..., exists=True, help="Path to structured band_score.json"),
    work_dir: Optional[Path] = typer.Option(None, "--work-dir", "-w", help="Workspace containing stems/ and pan_stems/"),
    top_k: int = typer.Option(4, "--top-k", help="Number of highest-residual windows to export for A/B review"),
    window_bars: int = typer.Option(4, "--window-bars", help="Window size in bars for residual ranking"),
    bars: Optional[str] = typer.Option(None, "--bars", help="Optional explicit bar range to export A/B clip, e.g. '2-9'"),
    channel: str = typer.Option("auto", "--channel", "-c", help="Lead channel override: auto, center, hard_l, hard_r, mixed"),
    as_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON report (including Missing/Extra per-beat diagnostics)"),
) -> None:
    """
    Agent Self-Audition & Residual Critique: synthesize BandScore (zero external dependencies),
    rank Top-K highest-mismatch bars, output per-beat Missing/Extra note diagnostics & Onset F1,
    render residual_overview.png, and export Stereo A/B + Sequential clips.
    """
    bs = BandScore.model_validate_json(band_score_json.read_text(encoding="utf-8"))
    wdir = (work_dir or band_score_json.parent).resolve()

    explicit_range = None
    if bars and "-" in bars:
        parts = bars.split("-", 1)
        explicit_range = (int(parts[0].strip()), int(parts[1].strip()))

    report = run_audition(
        score=bs,
        work_dir=wdir,
        top_k_windows=top_k,
        window_bars=window_bars,
        explicit_range=explicit_range,
        lead_channel=channel,
    )
    if as_json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    console.rule(f"[bold cyan]Agent Self-Audition & Spectral Residual Report ({report['lead_channel']})[/bold cyan]")
    _print_rhythm(report["rhythm_audit"])
    if report["mean_lead_exact_cqt_pct"] is not None:
        console.print(f"  • Mean Lead Synth vs Bound Stem (Exact-Pitch CQT): [bold green]{report['mean_lead_exact_cqt_pct']}%[/bold green]")
    if report["mean_guitars_exact_cqt_pct"] is not None:
        console.print(f"  • Mean Guitars Synth vs Guitar Stem (Exact-Pitch CQT): [cyan]{report['mean_guitars_exact_cqt_pct']}%[/cyan]")
    gsm = report.get("global_slot_metrics")
    if gsm:
        console.print(
            f"  • Anti-Goodhart Slot Metrics: Missing=[yellow]{gsm['missing_rate_pct']}%[/yellow] | "
            f"Extra=[yellow]{gsm['extra_rate_pct']}%[/yellow] | Onset F1=[cyan]{gsm['onset_f1_pct']}%[/cyan]"
        )
    console.print(f"  • Synthesized WAVs: [green]{wdir / 'audition'}[/green]")
    if report["residual_overview_png"]:
        console.print(f"  • Residual Overview PNG: [green]{report['residual_overview_png']}[/green]")
    if report["ab_clips"]:
        table = Table(title="Top Mismatch Windows (Exported A/B Clips & Missing/Extra Counts)")
        table.add_column("Bars")
        table.add_column("Residual", justify="right")
        table.add_column("Missing / Extra", justify="right")
        table.add_column("Stereo A/B (L=Orig, R=Synth)")
        for c in report["ab_clips"]:
            diag = report.get("bar_diagnostics", {}).get(c["bars"], {})
            miss_n = len(diag.get("missing_in_score", []))
            ext_n = len(diag.get("extra_or_wrong_in_score", []))
            table.add_row(c["bars"], f"{c['mean_residual']:.3f}", f"{miss_n} / {ext_n}", Path(c["ab_stereo"]).name)
        console.print(table)


@app.command("audit")
def audit_score(
    band_score_json: Path = typer.Argument(..., exists=True, help="Path to structured band_score.json"),
    work_dir: Optional[Path] = typer.Option(None, "--work-dir", "-w", help="Workspace containing stems/ and pan_stems/"),
    key_root: str = typer.Option("C", "--key", help="Fallback musical key root (e.g. C, G, D, Eb) if key_map absent"),
    mode: str = typer.Option("major", "--mode", help="Fallback scale mode: major or minor"),
    channel: str = typer.Option("auto", "--channel", "-c", help="Lead channel override: auto, center, hard_l, hard_r, mixed"),
    gp_file: Optional[Path] = typer.Option(None, "--gp", help="Optional .gp file to validate XML/ZIP integrity"),
) -> None:
    """
    V0.8 J-Rock Smart Quality Audit: dynamic local-key purity with chromatic/borrowed/passing whitelist,
    +12/+19st distortion harmonic ghost detection, Lead-vs-Rhythm half-step clash audit,
    dynamic-channel Lead-only exact-pitch CQT hit ratio + cyan-box overlays, and .gp XML check.
    """
    bs = BandScore.model_validate_json(band_score_json.read_text(encoding="utf-8"))
    wdir = (work_dir or band_score_json.parent).resolve()
    pan_dir = wdir / "pan_stems"
    ov_dir = wdir / "audit_overlays"

    km_override = bs.key_map or None
    if not km_override and (wdir / "key_map.json").exists():
        try:
            km_override = [KeySegment.model_validate(x) for x in json.loads((wdir / "key_map.json").read_text(encoding="utf-8"))]
        except Exception:
            km_override = None

    # Auto-select up to 3 active 8-bar Lead Guitar windows (never waste overlays on silent intro/verse bars!)
    lead_tr = next((t for t in bs.tracks if t.role == "lead_guitar"), None)
    active_lead_bars = sorted({n.bar for n in lead_tr.notes if n.bar}) if lead_tr else []
    ranges: list[tuple[int, int, str]] = []
    if active_lead_bars:
        first_b = active_lead_bars[0]
        mid_b = active_lead_bars[len(active_lead_bars) // 2]
        late_b = active_lead_bars[int(len(active_lead_bars) * 0.8)]
        for tag, sb in [("Lead_Early", first_b), ("Lead_Mid", mid_b), ("Lead_Climax", late_b)]:
            eb = min(bs.grid.total_bars, sb + 7)
            if not any(abs(sb - prev_s) < 6 for prev_s, _, _ in ranges):
                ranges.append((sb, eb, f"{tag}_B{sb}_{eb}"))
    if not ranges:
        ranges = [(1, min(8, bs.grid.total_bars), "Intro_B1_8")]

    report = audit_band_score(
        score=bs,
        key_root=key_root,
        mode=mode,
        pan_stems_dir=pan_dir if pan_dir.exists() else None,
        overlay_dir=ov_dir if pan_dir.exists() else None,
        overlay_ranges=ranges,
        key_map=km_override,
        lead_channel=channel,
    )
    report["rhythm_audit"] = audit_rhythm(bs, wdir, channel)
    (wdir / "audit_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _print_rhythm(report["rhythm_audit"])

    jc = report["jrock_harmony_audit"]
    console.rule(f"[bold cyan]V0.8 J-Rock Quality Audit ({report['key']} | channel={report['lead_channel']})[/bold cyan]")
    console.print(
        f"  • Non-diatonic Lead notes: {report['non_diatonic_lead_count']} "
        f"([green]{jc['legitimate_count']} legitimate J-Rock idioms[/green] | "
        f"[red]{jc['unexplained_count']} unexplained[/red] | "
        f"[yellow]{jc['harmonic_ghost_count']} harmonic ghost suspects[/yellow])"
    )
    if jc["unexplained"]:
        console.print(f"    Unexplained: {jc['unexplained'][:12]}")
    console.print(f"  • Lead-vs-Rhythm half-step clash bars: [yellow]{report['half_step_clash_bar_count']}[/yellow]")
    for lbl, info in report["lead_cqt_hits"].items():
        console.print(f"  • Lead-Only Exact-Pitch CQT [{lbl}]: [bold green]{info['hit_ratio_pct']}%[/bold green] ({info['note_count']} notes) -> {info['overlay_png']}")

    guitar_wav = wdir / "stems" / "guitar.wav"
    if guitar_wav.exists():
        ev = evaluate_self_audio_loop(bs, guitar_wav)
        console.print(f"  • Full Guitar Chroma Alignment: [cyan]{ev.overall_score:.1f}%[/cyan]")

    if gp_file and gp_file.exists():
        v = validate_gp_file(gp_file)
        console.print(f"  • [bold green]GP XML Validated:[/bold green] {v['tracks']} | {v['master_bars']} bars | {v['notes']} notes ({v['size_bytes']:,} bytes)")


@app.command("compile")
def compile_from_json(
    band_score_json: Path = typer.Argument(..., exists=True, help="Path to band_score.json"),
    out_file: Path = typer.Option(..., "--out", "-o", help="Output .gp (recommended) or .gp5 file path"),
    re_solve_fretboard: bool = typer.Option(False, "--solve/--no-solve", help="Re-run Zero-Drop biomechanical fretboard solver before compiling"),
    legato_fill: bool = typer.Option(False, "--legato-fill/--faithful-rests", help="Keep exact rests (default False) or fill tiny <=8th gaps"),
) -> None:
    """Fast (<1s) compile of structured band_score.json into native UTF-8 .gp or .gp5."""
    bs = BandScore.model_validate_json(band_score_json.read_text(encoding="utf-8"))
    if re_solve_fretboard:
        bs.tracks = [solve_track_fingering(t, bs.sections, preserve_all_notes=True, bpm=bs.grid.bpm, key_map=bs.key_map)[0] for t in bs.tracks]
        save_json(bs, band_score_json)
    if out_file.suffix.lower() == ".gp5":
        out = write_band_gp5(bs, out_file.resolve())
    else:
        out = write_band_gp(bs, out_file.resolve(), legato_fill=legato_fill)
    if out.suffix.lower() == ".gp":
        v = validate_gp_file(out)
        console.print(f"[bold green]Compiled & validated native .gp:[/bold green] {out} ({v['master_bars']} bars, {v['notes']} notes)")
    else:
        console.print(f"[bold green]Compiled .gp5:[/bold green] {out}")


@app.command("recompile")
def recompile_from_json(
    band_score_json: Path = typer.Argument(..., exists=True, help="Path to band_score.json"),
    out_file: Path = typer.Option(..., "--out", "-o", help="Output .gp or .gp5 file path"),
    re_solve_fretboard: bool = typer.Option(True, "--solve/--no-solve", help="Re-run DP fretboard solver before compiling"),
) -> None:
    """Alias for `compile --solve` (re-solves fretboard ergonomics before compiling)."""
    compile_from_json(band_score_json=band_score_json, out_file=out_file, re_solve_fretboard=re_solve_fretboard)


@app.command("run")
def run_pipeline(
    audio: Path = typer.Argument(..., exists=True, help="Input song audio (.mp3/.wav/.flac/.ogg)"),
    out_file: Optional[Path] = typer.Option(None, "--out", "-o", help="Output .gp (recommended) or .gp5 file path"),
    work_dir: Optional[Path] = typer.Option(None, "--work-dir", "-w", help="Intermediate workspace directory"),
    title: Optional[str] = typer.Option(None, "--title", help="Song title in score metadata"),
    artist: str = typer.Option("Band Tab AI", "--artist", help="Artist name in score metadata"),
    bpm: Optional[float] = typer.Option(None, "--bpm", help="Override detected BPM"),
    subdiv: str = typer.Option("auto", "--subdiv", help="Quantization grid: auto (8th for >=130 BPM), 8th, or 16th"),
    tuning: str = typer.Option("auto", "--tuning", help="Guitar tuning: auto, standard, half_step_down, drop_d, drop_db"),
    auto_capo: bool = typer.Option(False, "--auto-capo", help="Auto-detect capo for Rhythm guitar"),
    use_gemini: bool = typer.Option(False, "--gemini/--no-gemini", help="Use optional gemini-api CLI for section hints"),
    use_articulation: bool = typer.Option(True, "--articulation/--no-articulation", help="Enable strum re-articulation & Lead F0 bend/slide/vibrato"),
    include_keyboard: bool = typer.Option(True, "--keyboard/--no-keyboard", help="Include Keyboard/Piano track if genuinely present"),
    reference_gp: Optional[Path] = typer.Option(None, "--ref-gp", help="Optional reference .gp file for accuracy benchmark"),
    force: bool = typer.Option(False, "--force", help="Force rerun all cached stages"),
) -> None:
    """Optional automated draft baseline (for quick Drums/Bass/rough reference; Agent Mode `inspect` + `audition` + `audit` is strongly recommended for playable Guitar tabs)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    song_stem = audio.stem
    work = (work_dir or get_default_work_dir(song_stem)).resolve()
    work.mkdir(parents=True, exist_ok=True)
    target_path = (out_file or (work / f"{song_stem}.gp")).resolve()

    subdiv_val = None if subdiv == "auto" else (2 if subdiv == "8th" else 4)

    console.rule("[bold cyan]1/6 BS-RoFormer 6-Stem Separation & Dual Guitar Stereo Scan[/bold cyan]")
    wav_44k = ensure_44k_wav(audio, work / f"{song_stem}_44k.wav")
    sep = separate_song(
        input_audio=wav_44k,
        work_dir=work,
        model_dir=get_roformer_dir(),
        model_name=DEFAULT_ROFORMER_MODEL,
        force=force,
    )
    console.print(
        f"Duration: [green]{sep.duration_sec}s[/green] | Dual Guitar Detected: "
        f"[bold]{sep.guitar_stereo.dual_guitar_detected}[/bold] "
        f"(pan_spread={sep.guitar_stereo.pan_spread_score}, side/mid={sep.guitar_stereo.side_to_mid_ratio})"
    )

    console.rule("[bold cyan]2/6 beat_this Variable-Meter Grid & YourMT3+ Hybrid Transcription[/bold cyan]")
    grid, tracks = transcribe_all_stems(
        sep=sep,
        work_dir=work,
        checkpoint_path=get_yourmt3_ckpt(),
        bpm_override=bpm,
        include_keyboard=include_keyboard,
        subdivision=subdiv_val,
        force=force,
    )
    ts_counts = Counter(b.time_sig_num for b in grid.bars) if grid.bars else {grid.time_signature_num: grid.total_bars}
    console.print(
        f"Grid ([magenta]{grid.tracker_backend}[/magenta]): [bold green]{grid.bpm} BPM[/bold green] | "
        f"{grid.total_bars} bars | meters={dict(ts_counts)} | first_db={grid.first_downbeat_sec}s"
    )

    console.rule("[bold cyan]3/6 Musical Sectioning & Guitar Texture Hints[/bold cyan]")
    if use_gemini:
        sections = analyze_guitar_techniques_with_gemini(sep, grid, work, force=force)
    else:
        from .techniques import _build_default_sections
        sections = _build_default_sections(grid)
    console.print(f"Annotated [green]{len(sections)}[/green] musical sections.")

    console.rule("[bold cyan]4/6 Rhythm Strum Re-articulation & Lead F0 Bend/Slide/Vibrato[/bold cyan]")
    guitar_wav = Path(sep.guitar_stereo.guitar_full_path)
    if use_articulation:
        for t in tracks:
            if t.role == "rhythm_guitar":
                before = len(t.notes)
                t.notes = rearticulate_rhythm_strums(
                    t.notes,
                    guitar_wav=guitar_wav,
                    grid=grid,
                    rhythm_side=sep.guitar_stereo.recommended_rhythm_stem,
                    sections=sections,
                )
                brushes = sum(1 for n in t.notes if n.brush_dir)
                console.print(f"  Rhythm strums: {before} -> [bold green]{len(t.notes)}[/bold green] notes ({brushes} brush dir tagged)")
            elif t.role == "lead_guitar":
                t.notes = detect_lead_expressive_techniques(
                    t.notes,
                    guitar_wav=guitar_wav,
                    lead_side=sep.guitar_stereo.recommended_lead_stem,
                )
                nb = sum(1 for n in t.notes if n.bend)
                ns = sum(1 for n in t.notes if n.slide)
                nv = sum(1 for n in t.notes if n.vibrato)
                console.print(f"  Lead F0 FX: [yellow]{nb} bends[/yellow] | [cyan]{ns} slides[/cyan] | [magenta]{nv} vibratos[/magenta]")

    console.rule("[bold cyan]5/6 Auto-Tuning, Human-Playable Fretboard Solver & Score Compilation[/bold cyan]")
    all_g_notes = [n for t in tracks if t.role in ("lead_guitar", "rhythm_guitar") for n in t.notes]
    gem_hints = [s.tuning_hint for s in sections if s.tuning_hint in NAMED_GUITAR_TUNINGS]
    gem_top_hint = Counter(gem_hints).most_common(1)[0][0] if gem_hints else None

    if tuning == "auto":
        chosen_tuning_name, chosen_tuning = detect_best_guitar_tuning(all_g_notes, gemini_tuning_hint=gem_top_hint)
    else:
        chosen_tuning_name = tuning if tuning in NAMED_GUITAR_TUNINGS else "standard"
        chosen_tuning = list(NAMED_GUITAR_TUNINGS[chosen_tuning_name])
    console.print(f"Guitar Tuning: [bold yellow]{chosen_tuning_name}[/bold yellow] ({chosen_tuning})")

    solved_tracks = []
    for t in tracks:
        if t.role in ("lead_guitar", "rhythm_guitar"):
            t.tuning = list(chosen_tuning)
            t.tuning_name = chosen_tuning_name
            if t.role == "rhythm_guitar" and auto_capo:
                c = suggest_best_capo(t.notes, t.tuning)
                if c > 0:
                    t.capo = c
                    console.print(f"Auto-Capo suggested for {t.name}: [yellow]Capo {c}[/yellow]")
        solved_tracks.append(solve_track_fretboard(t, sections))

    band_score = BandScore(
        title=title or song_stem,
        artist=artist,
        source_audio=str(audio.resolve()),
        grid=grid,
        sections=sections,
        tracks=solved_tracks,
    )
    save_json(band_score, work / "band_score.json")
    _write_score_file(band_score, target_path)
    console.print(f"[bold green]Saved Guitar Pro score:[/bold green] {target_path}")

    console.rule("[bold cyan]6/6 Closed-Loop Verification & Playability Audit[/bold cyan]")
    self_eval = evaluate_self_audio_loop(band_score, sep.guitar_stereo.guitar_full_path)
    save_json(self_eval, work / "eval_self.json")
    for line in self_eval.notes:
        console.print(f"  [cyan]•[/cyan] {line}")

    if reference_gp and reference_gp.exists():
        ref_eval = evaluate_against_reference_gp(band_score, reference_gp)
        save_json(ref_eval, work / "eval_ref.json")
        for line in ref_eval.notes:
            console.print(f"  [yellow]★[/yellow] {line}")

    table = Table(title="Track Summary & Hard Playability Audit")
    table.add_column("Track")
    table.add_column("Role")
    table.add_column("Notes", justify="right")
    table.add_column("FX (B/S/V/PM)", justify="right")
    table.add_column("MaxSpan", justify="right")
    table.add_column("Wide(>4f)%", justify="right")
    table.add_column("Jump(>6f)%", justify="right")
    for t in solved_tracks:
        m = self_eval.track_metrics.get(t.name, {})
        if not t.is_percussion and t.role != "keyboard":
            fx_str = f"{sum(1 for n in t.notes if n.bend)}/{sum(1 for n in t.notes if n.slide)}/{sum(1 for n in t.notes if n.vibrato)}/{sum(1 for n in t.notes if n.palm_mute)}"
            max_sp = f"{int(m.get('max_span', 0))}f"
        else:
            fx_str = "-"
            max_sp = "-"
        table.add_row(
            t.name,
            t.role,
            str(len(t.notes)),
            fx_str,
            max_sp,
            f"{m.get('wide_span_gt4_pct', 0.0):.1f}%" if not t.is_percussion else "-",
            f"{m.get('big_jump_gt6_pct', 0.0):.1f}%" if not t.is_percussion else "-",
        )
    console.print(table)


if __name__ == "__main__":
    app()
