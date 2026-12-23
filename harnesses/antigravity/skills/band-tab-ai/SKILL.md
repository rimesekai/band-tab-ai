---
name: band-tab-ai
description: "Antigravity Full-Power Profile (Vision + Native Audio + CAGED): Streamlined 4-step Agent-native band score transcription outputting playable native UTF-8 Guitar Pro (.gp) files."
---

# Band Tab AI — Antigravity Profile (Vision + Native Audio + CAGED)

## Core Streamlined Agent-Native Pipeline (v0.9 — 4 Steps + CAGED + Low-FP Gate)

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


## Antigravity Exclusive Advantage (Direct Native Audio Listening)
- **Listen Directly via `read_file`**: Slice `8–20s` MP3 clips of isolated `stems/guitar.wav`, `stems/vocals.wav`, or `audition/seq_orig_then_synth_B*.mp3` (plus `0.68x` FFmpeg slow-down clips for fast passages) and listen directly with your native audio reader — no external `gemini-api` CLI needed!
- **Vocal Track Default**: Use concert-pitch **Harmonica (`midi_program=22`)** (or Alto Sax `65` if requested) for `role="vocal"` tracks; read isolated `vocal_cqt_B*.png` + optional `lyrics_bars.txt` so 2-voice chorus harmonies never drop out.
- **Zero Auto-Articulation Spam**: Only add bends, slides, or H/P that you clearly hear in the isolated stem — never blindly run `articulate --apply` on clean/reverb/shoegaze guitar tracks.
