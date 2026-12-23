# band-tab-ai (Codex Agent Instructions)

For music / guitar tab transcription tasks, read and follow `.agents/skills/band-tab-ai/SKILL.md`.
Use the Agent-Native loop: `band-tab-ai inspect` -> visual CQT transcription -> `band-tab-ai audition --json` -> `band-tab-ai audit` -> `band-tab-ai compile`.
Map each stem's rhythm before assigning pitches. Check every repeat against the stem and review `rhythm_audit` before export. Preserve manual corrections.
