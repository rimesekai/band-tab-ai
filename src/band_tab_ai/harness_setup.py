"""
Multi-Harness Adapter Installer (`band-tab-ai init-harness`):
Installs tailored Agent Skill / instruction packs for:
- antigravity  (Vision + Native Audio Gemini short-clip critique)
- claude-code  (CLAUDE.md + .claude/skills/band-tab-ai/SKILL.md — Vision + JSON Residual Loop)
- codex        (AGENTS.md + .agents/skills/band-tab-ai/SKILL.md — Vision + JSON Residual Loop)
- deepseek     (AGENTS.md + skills/band-tab-ai/SKILL.md — Vision + JSON Residual Loop + Mirror tips)
"""
from __future__ import annotations

from pathlib import Path

SUPPORTED_HARNESSES = ("antigravity", "claude-code", "codex", "deepseek")

_CORE_WORKFLOW = """## Core Streamlined Agent-Native Pipeline (v0.9 — 4 Steps + CAGED + Low-FP Gate)

> Philosophy: **Trust the LLM's own multimodal ears & eyes for musical transcription** — let deterministic local tools handle separation, spectrograms/LRC alignment, CAGED biomechanical fingering, native `.gp` compilation, and objective quality gating (zero noisy auto-rewriters!).

1. **Separate Audio & Render Guitar + Vocal CQT Spectrograms (`inspect`)**:
   ```bash
   band-tab-ai inspect "<song.flac>" --work-dir "./work/<song>" --lrc "<song.lrc>"
   ```
   Outputs 6-stem `stems/`, stereo guitar azimuth splits `pan_stems/` (`Hard-L / Center / Hard-R`), `beat_grid.json`, HMM `key_map.json`, Guitar `E2–E5` & Vocal `C3–C6` CQT PNGs, optional bar-aligned `lyrics_bars.txt`, `bass_roots.txt`, `click_check_B1_16.mp3`, and ready-to-import `drums_clean.json`.

2. **Direct Multimodal Transcription — Trust LLM Ears + Vision (`zoom` on demand)**:
   - Map attacks, rests and holds for each instrument before assigning pitches. Check `rhythm_reference.json` against the stem on a sixteenth-note grid. Use finer subdivisions or triplets where needed.
   - Check each repeat before copying a pattern. A held bass note followed by two sixteenths can have the same attack count as even eighths. Mark a continuation with `tie_to_next` on the preceding note. Give each new pick or strum its own attack.
   - Inspect `key_map.json`, `bass_roots.txt`, `lyrics_bars.txt` (if provided), and Guitar/Vocal CQT PNGs section by section (`Intro / Verse / Chorus / Solo / Bridge / Outro`).
   - If your harness supports native audio reading (`read_file` on `.mp3`/`.wav`), listen directly to isolated stem clips (and `0.68x` FFmpeg slow-downs for fast riffs/solos) instead of trusting heuristic DSP pitch trackers or external CLIs.
   - For fast 16th-note / triplet solos, use on-demand zoom:
     ```bash
     band-tab-ai zoom "./work/<song>" --bars 59-62 --subdiv 16
     ```
   - Write `band_score.json`. Use `bass_roots.txt` only as a pitch hint. Check passing notes, octave changes and rhythm against the bass stem. Review `drums_clean.json` before importing it. Use concert-pitch Harmonica (`midi_program=22`) for vocals by default. Verify guitar bends and slides before applying `articulate` suggestions.

3. **CAGED 5-Box + Zero-Drop Biomechanical TAB Arrangement (`fingering`)**:
   ```bash
   band-tab-ai fingering "./work/<song>/band_score.json" --json
   ```
   Locks guitar melodies into canonical key-aware **4-fret CAGED boxes** (`C/A/G/E/D` shapes) with **zero silent note drops**, avoids strings 5–6 for Lead Guitar (preferring clear strings 1–4 mid/high boxes without mid-phrase fret spikes), enforces 648mm fret geometry, 4-finger/barre chords, millisecond shift feasibility, and same-string H/P & slide locking.

4. **Low-False-Positive Quality Gate, Self-Audition & Native `.gp` Compile (`gate` + `audition` + `compile`)**:
   ```bash
   band-tab-ai audition "./work/<song>/band_score.json" --work-dir "./work/<song>" --json
   band-tab-ai audit "./work/<song>/band_score.json" --work-dir "./work/<song>"
   band-tab-ai gate "./work/<song>/band_score.json" --work-dir "./work/<song>"
   band-tab-ai compile "./work/<song>/band_score.json" --out "./output/<song>.gp"
   ```
   - Before compiling, review `rhythm_audit` for every stem. Check missing and extra attacks, short holds and rests against the recording. Use `audition --bars 17-20` with the score path to hear a specific range. Each `rhythm_*.wav` plays the stem on the left and the score on the right.
   - Preserve manual edits. Correct confirmed errors and repeat the checks. Report unresolved differences by instrument, bar and time. Weak attacks, bleed and reverb can mislead the detector.
   - `gate` enforces objective **P0 blockers** (valid UTF-8 GPIF XML, zero unplayable voicings, zero impossible ms shifts, valid technique physics, J-Rock smart harmony & zero simultaneous minor-2nd clashes) and **CAGED ergonomics** (`rapid_jump_gt6 <= 2%`, `box_stay >= 85%`), while printing raw CQT slot heuristics as non-blocking `[INFO]` diagnostics (pass `--strict-audio` only if desired).
   - `compile` exports native UTF-8 `.gp` ready for Guitar Pro 7/8 & TuxGuitar.
"""


def get_harness_files(harness: str) -> dict[str, str]:
    h = harness.strip().lower()
    if h == "antigravity":
        return {
            "skills/band-tab-ai/SKILL.md": f"""---
name: band-tab-ai
description: "Antigravity Full-Power Profile (Vision + Native Audio + CAGED): Streamlined 4-step Agent-native band score transcription outputting playable native UTF-8 Guitar Pro (.gp) files."
---

# Band Tab AI — Antigravity Profile (Vision + Native Audio + CAGED)

{_CORE_WORKFLOW}

## Antigravity Exclusive Advantage (Direct Native Audio Listening)
- **Listen Directly via `read_file`**: Slice `8–20s` MP3 clips of isolated `stems/guitar.wav`, `stems/vocals.wav`, or `audition/seq_orig_then_synth_B*.mp3` (plus `0.68x` FFmpeg slow-down clips for fast passages) and listen directly with your native audio reader — no external `gemini-api` CLI needed!
- **Vocal Track Default**: Use concert-pitch **Harmonica (`midi_program=22`)** (or Alto Sax `65` if requested) for `role="vocal"` tracks; read isolated `vocal_cqt_B*.png` + optional `lyrics_bars.txt` so 2-voice chorus harmonies never drop out.
- **Zero Auto-Articulation Spam**: Only add bends, slides, or H/P that you clearly hear in the isolated stem — never blindly run `articulate --apply` on clean/reverb/shoegaze guitar tracks.
"""
        }

    if h == "claude-code":
        skill_md = f"""---
name: band-tab-ai
description: "Claude Code Profile (Vision + Structured JSON Residual Loop): Transcribe J-Pop / J-Rock audio into playable native UTF-8 Guitar Pro (.gp) band scores using band-tab-ai CLI."
---

# Band Tab AI — Claude Code Profile

{_CORE_WORKFLOW}

## Claude Code Self-Correction Loop (No Audio Input Needed)
- Use your `Read` tool on `microscope_pack/*.png`, `audition/residual_overview.png`, and `audit_overlays/*.png` to visually inspect spectrograms and cyan note boxes.
- Because Claude Code does not listen to MP3 directly, rely on `band-tab-ai audition --json` (`bar_diagnostics.missing_in_score` and `bar_diagnostics.extra_or_wrong_in_score`) + `band-tab-ai audit` to catch missed notes, wrong octaves, and out-of-key ghosts automatically before handing the `.gp` to the user.
"""
        claude_md = """# band-tab-ai (Claude Code Instructions)

When asked to transcribe a song into Guitar Pro (`.gp`) tabs, follow `.claude/skills/band-tab-ai/SKILL.md`.
Always use the Agent-Native 4-step loop:
`band-tab-ai inspect` -> inspect E2-E5 CQT PNGs & author `band_score.json` -> `band-tab-ai audition --json` (fix `missing_in_score` / `extra_or_wrong_in_score`) -> `band-tab-ai audit` & `band-tab-ai compile`.
"""
        return {
            "CLAUDE.md": claude_md,
            ".claude/skills/band-tab-ai/SKILL.md": skill_md,
        }

    if h == "codex":
        skill_md = f"""---
name: band-tab-ai
description: "OpenAI Codex Profile (Vision + Structured JSON Residual Loop): Transcribe J-Pop / J-Rock audio into playable native UTF-8 Guitar Pro (.gp) band scores using band-tab-ai CLI."
---

# Band Tab AI — OpenAI Codex Profile

{_CORE_WORKFLOW}

## Codex Self-Correction Loop (Vision + JSON Diagnostics)
- Inspect `microscope_pack/*.png` and `audit_overlays/*.png` visually to align Lead Guitar melodies to the glowing CQT blocks and pick-attack onsets.
- Run `band-tab-ai audition --json` and iterate on `bar_diagnostics` (`missing_in_score` / `extra_or_wrong_in_score`) until high-residual bars are resolved, then compile native UTF-8 `.gp`.
"""
        agents_md = """# band-tab-ai (Codex Agent Instructions)

For music / guitar tab transcription tasks, read and follow `.agents/skills/band-tab-ai/SKILL.md`.
Use the Agent-Native loop: `band-tab-ai inspect` -> visual CQT transcription -> `band-tab-ai audition --json` -> `band-tab-ai audit` -> `band-tab-ai compile`.
Map each stem's rhythm before assigning pitches. Check every repeat against the stem and review `rhythm_audit` before export. Preserve manual corrections.
"""
        return {
            "AGENTS.md": agents_md,
            ".agents/skills/band-tab-ai/SKILL.md": skill_md,
        }

    if h == "deepseek":
        skill_md = f"""---
name: band-tab-ai
description: "DeepSeek Harness Profile (Vision + Structured JSON Residual Loop + Mirror Ready): Transcribe J-Pop / J-Rock audio into playable native UTF-8 Guitar Pro (.gp) band scores using band-tab-ai CLI."
---

# Band Tab AI — DeepSeek Harness Profile

> China network tip: set `HF_ENDPOINT=https://hf-mirror.com` before running `band-tab-ai setup`.

{_CORE_WORKFLOW}

## DeepSeek Visual + Structured Residual Loop
- Read `microscope_pack/*.png` (full `E2–E5` range + pick-attack onset envelope) together with `bass_roots.txt` and `pure_lead_ridges.txt`.
- Use `band-tab-ai audition --json` (`bar_diagnostics.missing_in_score` and `bar_diagnostics.extra_or_wrong_in_score`) to objectively detect missed low pedal tones, octave slips, or spurious extra notes without needing audio playback, then verify cyan-box alignment in `audit_overlays/*.png`.
"""
        agents_md = """# band-tab-ai (DeepSeek Harness Instructions)

When transcribing songs into playable Guitar Pro (`.gp`) scores, follow `skills/band-tab-ai/SKILL.md`.
Workflow: `band-tab-ai inspect` -> inspect full-range CQT PNGs & author `band_score.json` -> `band-tab-ai audition --json` -> `band-tab-ai audit` -> `band-tab-ai compile`.
"""
        return {
            "AGENTS.md": agents_md,
            "skills/band-tab-ai/SKILL.md": skill_md,
        }

    raise ValueError(f"Unsupported harness '{harness}'. Choose one of: {', '.join(SUPPORTED_HARNESSES)}")


def install_harness_pack(harness: str, target_dir: str | Path) -> list[Path]:
    root = Path(target_dir).resolve()
    files = get_harness_files(harness)
    written: list[Path] = []
    for rel, content in files.items():
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
        written.append(dest)
    return written
