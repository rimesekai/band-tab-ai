from __future__ import annotations

import json
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

from .harmony import key_for_bar, key_to_gpif_signature
from .schema import BandScore, NoteEvent, TrackScore

# 24 ticks per quarter note (96 ticks per 4/4 bar):
# Exactly represents Whole(96), Half(48), Quarter(24), Eighth(12), 16th(6), 32nd(3),
# Dotted durations (72, 36, 18, 9), AND 8th-Triplets(8) & 16th-Triplets(4)!
TICKS_PER_BEAT = 24

# (ticks, GPIF NoteValue, is_dotted, tuplet_num, tuplet_den)
TICK_TO_GPIF_RHYTHM: list[tuple[int, str, bool, int | None, int | None]] = [
    (96, "Whole", False, None, None),
    (72, "Half", True, None, None),
    (48, "Half", False, None, None),
    (36, "Quarter", True, None, None),
    (24, "Quarter", False, None, None),
    (18, "Eighth", True, None, None),
    (12, "Eighth", False, None, None),
    (9, "16th", True, None, None),
    (8, "Eighth", False, 3, 2),   # 8th-note triplet (3 in the time of 2)
    (6, "16th", False, None, None),
    (4, "16th", False, 3, 2),     # 16th-note triplet
    (3, "32nd", False, None, None),
]


def _midi_to_pitch_xml(midi_num: int, octave_shift: int = 0) -> str:
    pitch_steps = [
        ("C", ""), ("C", "#"), ("D", ""), ("D", "#"), ("E", ""), ("F", ""),
        ("F", "#"), ("G", ""), ("G", "#"), ("A", ""), ("A", "#"), ("B", ""),
    ]
    m = max(0, min(127, int(midi_num)))
    step, acc = pitch_steps[m % 12]
    octave = (m // 12) - 1 + octave_shift
    acc_xml = f"<Accidental>{acc}</Accidental>" if acc else "<Accidental />"
    return f"<Pitch><Step>{step}</Step>{acc_xml}<Octave>{octave}</Octave></Pitch>"


def _split_ticks(
    n_ticks: int,
    prefer_tuplet: int | None = None,
) -> list[tuple[str, bool, int | None, int | None]]:
    """Decompose an integer tick duration (24 ticks/beat) into exact GPIF rhythm tokens."""
    res: list[tuple[str, bool, int | None, int | None]] = []
    rem = int(n_ticks)
    if rem <= 0:
        return res

    # If explicitly tagged as a triplet/sextuplet note, check exact tuplet match first
    if prefer_tuplet in (3, 6):
        if rem == 8:
            return [("Eighth", False, 3, 2)]
        if rem == 4:
            return [("16th", False, 3, 2)]
        if rem == 16:
            return [("Quarter", False, 3, 2)]

    # Exact DP decomposition prefers non-tuplet rhythms unless remainder needs triplets
    # First try clean non-tuplet greedy when divisible by 3 (standard binary/dotted grid)
    if rem % 3 == 0:
        binary_table = [r for r in TICK_TO_GPIF_RHYTHM if r[3] is None]
        tmp = rem
        parts: list[tuple[str, bool, int | None, int | None]] = []
        while tmp > 0:
            matched = False
            for tks, nv, dot, tn, td in binary_table:
                if tks <= tmp:
                    parts.append((nv, dot, tn, td))
                    tmp -= tks
                    matched = True
                    break
            if not matched:
                break
        if tmp == 0:
            return parts

    # General exact greedy over full table (handles 8th/16th triplets cleanly!)
    while rem > 0:
        matched = False
        for tks, nv, dot, tn, td in TICK_TO_GPIF_RHYTHM:
            if tks <= rem:
                res.append((nv, dot, tn, td))
                rem -= tks
                matched = True
                break
        if not matched:
            # Handle tiny residual 1-2 ticks by rounding cleanly into a 32nd note
            res.append(("32nd", False, None, None))
            break
    return res


def _drum_instrument_set_xml(pitches: set[int]) -> tuple[str, dict[int, int]]:
    """Return the GPIF kit and its zero-based articulation index for each MIDI pitch."""
    items = [
        ("Kick", "kick", 0, 36, "noteheadBlack"),
        ("Snare", "snare", 3, 38, "noteheadBlack"),
        ("Side Stick", "snare", 3, 37, "noteheadXBlack"),
        ("Closed Hi-Hat", "hiHat", -1, 42, "noteheadXBlack"),
        ("Pedal Hi-Hat", "hiHat", 9, 44, "noteheadXBlack"),
        ("Open Hi-Hat", "hiHat", -1, 46, "noteheadCircleX"),
        ("Low Floor Tom", "tom", 6, 41, "noteheadBlack"),
        ("High Floor Tom", "tom", 5, 43, "noteheadBlack"),
        ("Low Tom", "tom", 4, 45, "noteheadBlack"),
        ("Low-Mid Tom", "tom", 2, 47, "noteheadBlack"),
        ("Hi-Mid Tom", "tom", 1, 48, "noteheadBlack"),
        ("High Tom", "tom", 0, 50, "noteheadBlack"),
        ("Crash 1", "cymbal", -2, 49, "noteheadXBlack"),
        ("Crash 2", "cymbal", -3, 57, "noteheadXBlack"),
        ("Ride 1", "cymbal", 0, 51, "noteheadXBlack"),
        ("Ride Bell", "cymbal", 0, 53, "noteheadDiamondBlackWide"),
        ("China", "cymbal", -2, 52, "noteheadXBlack"),
    ]
    # Imported scores can use percussion outside the built-in kit.
    for pitch in sorted(pitches - {item[3] for item in items}):
        items.append((f"Percussion {pitch}", "percussion", 3, pitch, "noteheadBlack"))

    elem_xmls = []
    indices = {}
    for name, etype, line, midi_n, nh in items:
        indices[midi_n] = len(elem_xmls)
        elem_xmls.append(
            f"""<Element>
<Name>{name}</Name>
<Type>{etype}</Type>
<SoundbankName />
<Articulations>
<Articulation>
<Name>{name}</Name>
<StaffLine>{line}</StaffLine>
<Noteheads>{nh} {nh} {nh}</Noteheads>
<TechniquePlacement>outside</TechniquePlacement>
<TechniqueSymbol />
<InputMidiNumbers>{midi_n}</InputMidiNumbers>
<OutputRSESound />
<OutputMidiNumber>{midi_n}</OutputMidiNumber>
</Articulation>
</Articulations>
</Element>"""
        )
    xml = (
        "<InstrumentSet><Name>Drums</Name><Type>drumKit</Type><LineCount>5</LineCount><Elements>"
        + "\n".join(elem_xmls)
        + "</Elements></InstrumentSet>"
    )
    return xml, indices


def _pitched_instrument_set_xml(role: str, midi_program: int = 0) -> str:
    if role == "bass":
        name, itype = "Electric Bass", "electricBass"
    elif role == "keyboard":
        name, itype = "Acoustic Piano", "acousticPiano"
    elif role == "vocal":
        # Keep Type='vocals' so GP7/8 & TuxGuitar render concert pitch (no Eb sax transposition)
        if midi_program == 22:
            name, itype = "Harmonica", "vocals"
        elif midi_program in (64, 65, 66, 67):
            name, itype = "Alto Sax", "vocals"
        else:
            name, itype = "Lead Vocals", "vocals"
    else:
        name, itype = "Electric Guitar", "electricGuitar"
    return f"""<InstrumentSet>
<Name>{name}</Name>
<Type>{itype}</Type>
<LineCount>5</LineCount>
<Elements>
<Element>
<Name>Pitched</Name>
<Type>pitched</Type>
<SoundbankName />
<Articulations>
<Articulation>
<Name />
<StaffLine>0</StaffLine>
<Noteheads>noteheadBlack noteheadHalf noteheadWhole</Noteheads>
<TechniquePlacement>outside</TechniquePlacement>
<TechniqueSymbol />
<InputMidiNumbers />
<OutputRSESound />
<OutputMidiNumber>0</OutputMidiNumber>
</Articulation>
</Articulations>
</Element>
</Elements>
</InstrumentSet>"""


def _build_track_xml(t_idx: int, ts: TrackScore, primary_ch: int, secondary_ch: int, drum_set_xml: str) -> str:
    safe_name = escape(ts.name)
    short_map = {
        "lead_guitar": "ld.gt.",
        "rhythm_guitar": "ry.gt.",
        "bass": "el.bs.",
        "drums": "drm.",
        "keyboard": "pno.",
        "vocal": "voc.",
    }
    color_map = {
        "lead_guitar": "224 92 78",
        "rhythm_guitar": "235 152 78",
        "bass": "74 144 217",
        "drums": "140 140 155",
        "keyboard": "106 184 128",
        "vocal": "188 122 224",
    }
    icon_map = {
        "lead_guitar": 5,
        "rhythm_guitar": 4,
        "bass": 6,
        "drums": 18,
        "keyboard": 1,
        "vocal": 19,
    }
    short_name = short_map.get(ts.role, "tr.")
    color = color_map.get(ts.role, "200 120 100")
    icon_id = icon_map.get(ts.role, 4)

    # GPIF Tuning/Pitches is LOWEST string -> HIGHEST string!
    # Our TrackScore.tuning is HIGHEST -> LOWEST (GP5 order), so reverse it!
    if ts.is_percussion:
        pitches_str = "0 0 0 0 0 0"
        inst_label = "Undefined"
        playing_style = "Default"
        transpose_oct = 0
        inst_set_xml = drum_set_xml
        sound_path = "Drums/Drums/Drumkit"
        bitset = "000000"
    elif ts.role == "bass":
        low_to_high = list(reversed(ts.tuning))
        pitches_str = " ".join(str(p) for p in low_to_high)
        inst_label = "Bass"
        playing_style = "StringedFinger"
        transpose_oct = -1
        inst_set_xml = _pitched_instrument_set_xml(ts.role)
        sound_path = "Stringed/Basses/Clean Bass"
        bitset = "0" * len(low_to_high)
    elif ts.role in ("keyboard", "vocal"):
        pitches_str = "40 45 50 55 59 64"
        inst_label = "Guitar"
        playing_style = "Default"
        transpose_oct = 0
        inst_set_xml = _pitched_instrument_set_xml(ts.role, ts.midi_program)
        if ts.role == "vocal":
            if ts.midi_program == 22:
                sound_path = "Wind/Harmonica/Harmonica"
            elif ts.midi_program in (64, 65, 66, 67):
                sound_path = "Wind/Saxophones/Alto Sax"
            else:
                sound_path = "Vocals/Vocals/Voice Oohs"
        else:
            sound_path = "Orchestra/Keyboard/Acoustic Piano"
        bitset = "000000"
    else:
        low_to_high = list(reversed(ts.tuning))
        pitches_str = " ".join(str(p) for p in low_to_high)
        inst_label = "Guitar"
        playing_style = "StringedPick"
        transpose_oct = -1
        inst_set_xml = _pitched_instrument_set_xml(ts.role)
        sound_path = (
            "Stringed/Electric Guitars/Overdrive Guitar"
            if ts.role == "lead_guitar"
            else "Stringed/Electric Guitars/Distortion Guitar"
        )
        bitset = "0" * len(low_to_high)

    pan_f = round(max(0.0, min(1.0, ts.pan / 16.0)), 2)

    return f"""<Track id="{t_idx}">
<Name>{safe_name}</Name>
<ShortName>{short_name}</ShortName>
<Color>{color}</Color>
<SystemsDefautLayout>4</SystemsDefautLayout>
<AutoBrush />
<PalmMute>0.3</PalmMute>
<AutoAccentuation>0.2</AutoAccentuation>
<PlayingStyle>{playing_style}</PlayingStyle>
<IconId>{icon_id}</IconId>
{inst_set_xml}
<Transpose>
<Chromatic>0</Chromatic>
<Octave>{transpose_oct}</Octave>
</Transpose>
<RSE>
<ChannelStrip version="E56">
<Parameters>0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0 0.5 {pan_f} 0.78 0.5 0.5 0.5</Parameters>
</ChannelStrip>
</RSE>
<ForcedSound>-1</ForcedSound>
<Sounds>
<Sound>
<Name>{safe_name}</Name>
<Label>{safe_name}</Label>
<Path>{sound_path}</Path>
<Role>Factory</Role>
<MIDI>
<LSB>0</LSB>
<MSB>0</MSB>
<Program>{int(ts.midi_program)}</Program>
</MIDI>
</Sound>
</Sounds>
<MidiConnection>
<Port>0</Port>
<PrimaryChannel>{primary_ch}</PrimaryChannel>
<SecondaryChannel>{secondary_ch}</SecondaryChannel>
<ForeOneChannelPerString>false</ForeOneChannelPerString>
</MidiConnection>
<PlaybackState>Default</PlaybackState>
<AudioEngineState>MIDI</AudioEngineState>
<Staves>
<Staff>
<Properties>
<Property name="CapoFret"><Fret>{int(ts.capo)}</Fret></Property>
<Property name="FretCount"><Number>24</Number></Property>
<Property name="PartialCapoFret"><Fret>0</Fret></Property>
<Property name="PartialCapoStringFlags"><Bitset>{bitset}</Bitset></Property>
<Property name="Tuning">
<Pitches>{pitches_str}</Pitches>
<Flat />
<Instrument>{inst_label}</Instrument>
<Label />
<LabelVisible>true</LabelVisible>
</Property>
<Property name="ChordCollection"><Items /></Property>
<Property name="ChordWorkingSet"><Items /></Property>
<Property name="DiagramCollection"><Items /></Property>
<Property name="DiagramWorkingSet"><Items /></Property>
</Properties>
</Staff>
</Staves>
</Track>"""


def write_band_gp(
    band_score: BandScore,
    out_path: str | Path,
    legato_fill: bool = False,
) -> Path:
    """
    V0.8 Native Guitar Pro 7/8 (.gp) Compiler (ZIP + UTF-8 Content/score.gpif):
    - 100% UTF-8 native (CJK titles & section markers never garble)
    - 24-ticks/quarter rhythm engine: Whole, Half, Quarter, 8th, 16th, 32nd, dotted, AND 8th/16th Triplets!
    - Faithful rest preservation by default (`legato_fill=False` never swallows staccato rests!)
    - Full expressive GPIF techniques: Hammer-On/Pull-Off (`HopoOrigin`/`HopoDestination`),
      Bend / Bend-Release / Pre-Bend, Natural/Pinch/Artificial Harmonics, all Slide types,
      Vibrato, Palm Mute, Dead Note (X), Let Ring, Brush direction, Cross-bar Ties
    - Dynamic per-bar `<Key>` signatures from `band_score.key_map`
    """
    out_file = Path(out_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    bars_meta = band_score.grid.bars
    total_bars = len(bars_meta) if bars_meta else max(1, band_score.grid.total_bars)
    base_tempo = max(40, min(300, int(round(band_score.grid.bpm))))

    # Build Rhythm table dynamically (key = (NoteValue, dotted, tuplet_num, tuplet_den))
    rhythm_map: dict[tuple[str, bool, int | None, int | None], int] = {}
    rhythm_xmls: list[str] = []

    def get_rhythm_id(
        note_val: str,
        dotted: bool,
        tuplet_num: int | None = None,
        tuplet_den: int | None = None,
    ) -> int:
        key = (note_val, dotted, tuplet_num, tuplet_den)
        if key not in rhythm_map:
            rid = len(rhythm_xmls)
            rhythm_map[key] = rid
            dot_xml = '<AugmentationDot count="1" />' if dotted else ""
            tup_xml = (
                f'<PrimaryTuplet num="{tuplet_num}" den="{tuplet_den}" />'
                if (tuplet_num and tuplet_den)
                else ""
            )
            rhythm_xmls.append(f'<Rhythm id="{rid}"><NoteValue>{note_val}</NoteValue>{dot_xml}{tup_xml}</Rhythm>')
        return rhythm_map[key]

    # Build Tempo Automations & per-bar tick lengths
    tempo_autos: list[str] = [
        f"""<Automation>
<Type>Tempo</Type>
<Linear>false</Linear>
<Bar>0</Bar>
<Position>0</Position>
<Visible>true</Visible>
<Value>{base_tempo} 2</Value>
</Automation>"""
    ]
    bar_ticks_list: list[int] = []
    bar_ts_list: list[tuple[int, int]] = []
    last_tempo = base_tempo

    for bar_idx in range(1, total_bars + 1):
        if bars_meta and bar_idx <= len(bars_meta):
            bm = bars_meta[bar_idx - 1]
            ts_num, ts_den = bm.time_sig_num, bm.time_sig_den
            cur_tempo = max(40, min(300, int(round(bm.bpm))))
        else:
            ts_num, ts_den = band_score.grid.time_signature_num, band_score.grid.time_signature_den
            cur_tempo = base_tempo

        bar_ts_list.append((ts_num, ts_den))
        # Quarter-note beats in bar = ts_num * (4 / ts_den) -> ticks = beats * 24
        bar_ticks_list.append(int(round(ts_num * (4.0 / ts_den) * TICKS_PER_BEAT)))

        if bar_idx > 1 and abs(cur_tempo - last_tempo) >= 4:
            tempo_autos.append(
                f"""<Automation>
<Type>Tempo</Type>
<Linear>false</Linear>
<Bar>{bar_idx - 1}</Bar>
<Position>0</Position>
<Visible>true</Visible>
<Value>{cur_tempo} 2</Value>
</Automation>"""
            )
            last_tempo = cur_tempo

    # Build Tracks XML
    tracks_xml: list[str] = []
    drum_set_xml, drum_indices = _drum_instrument_set_xml(
        {n.pitch for ts in band_score.tracks if ts.is_percussion for n in ts.notes}
    )
    next_ch = 0
    for t_idx, ts in enumerate(band_score.tracks):
        if ts.is_percussion:
            p_ch, s_ch = 9, 9
        else:
            if next_ch == 9:
                next_ch = 10
            p_ch = next_ch
            s_ch = next_ch + 1 if next_ch + 1 != 9 else 10
            next_ch = s_ch + 1
            if next_ch >= 16:
                next_ch = 14
                s_ch = 15
        tracks_xml.append(_build_track_xml(t_idx, ts, p_ch, s_ch, drum_set_xml))

    # Index notes per track & bar
    track_bar_notes: list[dict[int, list[NoteEvent]]] = []
    for ts in band_score.tracks:
        by_b: dict[int, list[NoteEvent]] = defaultdict(list)
        for n in ts.notes:
            if n.bar is not None and 1 <= n.bar <= total_bars:
                by_b[n.bar].append(n)
        track_bar_notes.append(by_b)

    # Track cross-bar tie incoming keys: (track_idx, next_bar_num) -> set[(string_or_0, pitch)]
    incoming_bar_ties: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)

    # Section labels by bar (UTF-8 Chinese/Japanese/English cleanly supported!)
    section_by_bar: dict[int, str] = {}
    for sec in band_score.sections:
        label = sec.label
        if sec.notes_summary:
            label = f"{sec.label} - {sec.notes_summary}"
        section_by_bar[sec.start_bar] = label

    master_bars_xml: list[str] = []
    bars_xml: list[str] = []
    voices_xml: list[str] = []
    beats_xml: list[str] = []
    notes_xml: list[str] = []

    next_bar_id = 0
    next_voice_id = 0
    next_beat_id = 0
    next_note_id = 0

    def emit_note(
        ev: NoteEvent,
        ts: TrackScore,
        is_tie_dest: bool,
        is_tie_orig: bool,
        part_i: int,
        is_hopo_dest: bool = False,
    ) -> int:
        nonlocal next_note_id
        nid = next_note_id
        next_note_id += 1

        props: list[str] = []
        extras: list[str] = []

        if is_tie_orig or is_tie_dest:
            extras.append(
                f'<Tie origin="{"true" if is_tie_orig else "false"}" destination="{"true" if is_tie_dest else "false"}" />'
            )

        if ts.is_percussion:
            props.append(f'<Property name="Midi"><Number>{int(ev.pitch)}</Number></Property>')
        elif ts.role in ("keyboard", "vocal"):
            props.append(f'<Property name="ConcertPitch">{_midi_to_pitch_xml(ev.pitch, 0)}</Property>')
            props.append(f'<Property name="TransposedPitch">{_midi_to_pitch_xml(ev.pitch, 0)}</Property>')
            props.append(f'<Property name="Midi"><Number>{int(ev.pitch)}</Number></Property>')
        else:
            # Convert GP5 string (1=highest..N=lowest) -> GPIF string (0=lowest..N-1=highest)
            n_strings = len(ts.tuning)
            gpif_str = max(0, min(n_strings - 1, n_strings - int(ev.string or 1)))
            fret_val = max(0, int(ev.fret or 0))
            props.append(f'<Property name="ConcertPitch">{_midi_to_pitch_xml(ev.pitch, 0)}</Property>')
            props.append(f'<Property name="TransposedPitch">{_midi_to_pitch_xml(ev.pitch, 1)}</Property>')
            props.append(f'<Property name="Midi"><Number>{int(ev.pitch)}</Number></Property>')
            props.append(f'<Property name="String"><String>{gpif_str}</String></Property>')
            props.append(f'<Property name="Fret"><Fret>{fret_val}</Fret></Property>')

            if ev.palm_mute:
                props.append('<Property name="PalmMuted"><Enable /></Property>')
            if ev.dead_note:
                extras.append("<AntiAccent>Normal</AntiAccent>")
                props.append('<Property name="Muted"><Enable /></Property>')
            if ev.let_ring:
                extras.append("<LetRing />")
            if part_i == 0:
                if ev.vibrato:
                    extras.append("<Vibrato>Slight</Vibrato>")
                if ev.hammer_pull:
                    props.append('<Property name="HopoOrigin"><Enable /></Property>')
                if is_hopo_dest:
                    props.append('<Property name="HopoDestination"><Enable /></Property>')
                if ev.harmonic in ("natural", "pinch", "artificial"):
                    ht_map = {"natural": "Natural", "pinch": "Pinch", "artificial": "Artificial"}
                    props.append(f'<Property name="HarmonicType"><HType>{ht_map[ev.harmonic]}</HType></Property>')
                    props.append(f'<Property name="HarmonicFret"><HFret>{float(fret_val)}</HFret></Property>')
                if ev.bend and (ev.bend_semitones > 0 or ev.bend_pre):
                    semi = ev.bend_semitones if ev.bend_semitones > 0 else 1.0
                    dest_val = int(round(semi * 100))
                    props.append('<Property name="Bended"><Enable /></Property>')
                    props.append('<Property name="BendOriginOffset"><Float>0</Float></Property>')
                    if ev.bend_pre:
                        props.append(f'<Property name="BendOriginValue"><Float>{dest_val}</Float></Property>')
                        if ev.bend_release:
                            props.append('<Property name="BendMiddleOffset1"><Float>50</Float></Property>')
                            props.append('<Property name="BendMiddleOffset2"><Float>50</Float></Property>')
                            props.append(f'<Property name="BendMiddleValue"><Float>{dest_val}</Float></Property>')
                            props.append('<Property name="BendDestinationOffset"><Float>100</Float></Property>')
                            props.append('<Property name="BendDestinationValue"><Float>0</Float></Property>')
                        else:
                            props.append('<Property name="BendMiddleOffset1"><Float>50</Float></Property>')
                            props.append('<Property name="BendMiddleOffset2"><Float>50</Float></Property>')
                            props.append(f'<Property name="BendMiddleValue"><Float>{dest_val}</Float></Property>')
                            props.append('<Property name="BendDestinationOffset"><Float>100</Float></Property>')
                            props.append(f'<Property name="BendDestinationValue"><Float>{dest_val}</Float></Property>')
                    else:
                        props.append('<Property name="BendOriginValue"><Float>0</Float></Property>')
                        if ev.bend_release:
                            props.append('<Property name="BendMiddleOffset1"><Float>33</Float></Property>')
                            props.append('<Property name="BendMiddleOffset2"><Float>66</Float></Property>')
                            props.append(f'<Property name="BendMiddleValue"><Float>{dest_val}</Float></Property>')
                            props.append('<Property name="BendDestinationOffset"><Float>100</Float></Property>')
                            props.append('<Property name="BendDestinationValue"><Float>0</Float></Property>')
                        else:
                            props.append('<Property name="BendMiddleOffset1"><Float>50</Float></Property>')
                            props.append('<Property name="BendMiddleOffset2"><Float>50</Float></Property>')
                            props.append(f'<Property name="BendMiddleValue"><Float>{dest_val}</Float></Property>')
                            props.append('<Property name="BendDestinationOffset"><Float>100</Float></Property>')
                            props.append(f'<Property name="BendDestinationValue"><Float>{dest_val}</Float></Property>')
                if ev.slide and ev.slide_type:
                    flag_map = {
                        "shift": 1,
                        "legato": 2,
                        "out_down": 4,
                        "out_up": 8,
                        "into_below": 16,
                        "into_above": 32,
                    }
                    fl = flag_map.get(ev.slide_type, 1)
                    props.append(f'<Property name="Slide"><Flags>{fl}</Flags></Property>')

        extra_str = "\n".join(extras)
        props_str = "\n".join(props)
        notes_xml.append(
            f"""<Note id="{nid}">
<InstrumentArticulation>{drum_indices[ev.pitch] if ts.is_percussion else 0}</InstrumentArticulation>
{extra_str}
<Properties>
{props_str}
</Properties>
</Note>"""
        )
        return nid

    def emit_rest_beats(n_ticks: int) -> list[int]:
        nonlocal next_beat_id
        ids: list[int] = []
        for nv, dotted, tn, td in _split_ticks(n_ticks):
            rid = get_rhythm_id(nv, dotted, tn, td)
            bid = next_beat_id
            next_beat_id += 1
            beats_xml.append(f'<Beat id="{bid}"><Dynamic>MF</Dynamic><Rhythm ref="{rid}" /></Beat>')
            ids.append(bid)
        return ids

    # Build every bar across all tracks
    for bar_i in range(total_bars):
        bar_num = bar_i + 1
        ts_num, ts_den = bar_ts_list[bar_i]
        bar_ticks = bar_ticks_list[bar_i]
        bar_ids_for_mb: list[str] = []

        for t_idx, ts in enumerate(band_score.tracks):
            bar_id = next_bar_id
            next_bar_id += 1
            bar_ids_for_mb.append(str(bar_id))

            voice_id = next_voice_id
            next_voice_id += 1

            bar_notes = track_bar_notes[t_idx].get(bar_num, [])
            by_tick: dict[int, list[NoteEvent]] = defaultdict(list)
            for n in bar_notes:
                tk = int(round((n.beat_pos or 0.0) * TICKS_PER_BEAT))
                tk = max(0, min(bar_ticks - 3, tk))
                by_tick[tk].append(n)

            voice_beat_ids: list[int] = []
            if not by_tick:
                voice_beat_ids.extend(emit_rest_beats(bar_ticks))
            else:
                onset_ticks = sorted(by_tick.keys())
                cursor = 0
                pending_hopo_strings: set[int] = set()
                in_ties = incoming_bar_ties.get((t_idx, bar_num), set())

                for idx_s, tick in enumerate(onset_ticks):
                    if tick > cursor:
                        voice_beat_ids.extend(emit_rest_beats(tick - cursor))
                        cursor = tick
                        pending_hopo_strings.clear()

                    next_tick = onset_ticks[idx_s + 1] if idx_s + 1 < len(onset_ticks) else bar_ticks
                    avail = max(3, next_tick - tick)
                    evs = by_tick[tick]

                    if ts.is_percussion:
                        desired_ticks = min(avail, 12)  # crisp 8th-note default for percussion
                    else:
                        max_dur_beats = max((e.duration_beats or 0.5) for e in evs)
                        raw_ticks = int(round(max_dur_beats * TICKS_PER_BEAT))
                        desired_ticks = max(3, min(avail, raw_ticks))
                        if legato_fill and (avail - desired_ticks) <= 12 and desired_ticks >= 12:
                            desired_ticks = avail

                    tuplet_hint = next((e.tuplet for e in evs if e.tuplet in (3, 6)), None)
                    parts = _split_ticks(desired_ticks, prefer_tuplet=tuplet_hint)

                    for part_i, (nv, dotted, tn, td) in enumerate(parts):
                        rid = get_rhythm_id(nv, dotted, tn, td)
                        bid = next_beat_id
                        next_beat_id += 1

                        is_last_part = (part_i == len(parts) - 1)
                        note_ids: list[str] = []
                        used_strings: set[int] = set()
                        next_hopo_strings: set[int] = set()

                        for ev in evs:
                            if not ts.is_percussion and ts.role not in ("keyboard", "vocal"):
                                if ev.string is None or ev.fret is None or ev.string in used_strings:
                                    continue
                                used_strings.add(ev.string)

                            tie_key = (int(ev.string or 0), int(ev.pitch))
                            cross_in = (tick == 0 and part_i == 0 and tie_key in in_ties)
                            is_tie_dest = (part_i > 0) or cross_in

                            cross_out = False
                            if is_last_part and (tick + desired_ticks >= bar_ticks) and bar_num < total_bars:
                                raw_end_ticks = tick + int(round((ev.duration_beats or 0.5) * TICKS_PER_BEAT))
                                if ev.tie_to_next or raw_end_ticks > bar_ticks:
                                    cross_out = True
                                    incoming_bar_ties[(t_idx, bar_num + 1)].add(tie_key)
                            is_tie_orig = (not is_last_part) or cross_out

                            is_hopo_dest = bool(
                                part_i == 0
                                and not ts.is_percussion
                                and ts.role not in ("keyboard", "vocal")
                                and ev.string in pending_hopo_strings
                            )
                            if part_i == 0 and ev.hammer_pull and ev.string is not None:
                                next_hopo_strings.add(ev.string)

                            note_ids.append(
                                str(emit_note(ev, ts, is_tie_dest, is_tie_orig, part_i, is_hopo_dest=is_hopo_dest))
                            )

                        if part_i == 0:
                            pending_hopo_strings = next_hopo_strings

                        b_props: list[str] = []
                        if part_i == 0 and not ts.is_percussion and ts.role not in ("keyboard", "vocal"):
                            b_dirs = [e.brush_dir for e in evs if e.brush_dir in ("down", "up")]
                            if b_dirs and len(note_ids) >= 2:
                                d_str = "Down" if b_dirs[0] == "down" else "Up"
                                b_props.append(f'<Property name="Brush"><Direction>{d_str}</Direction></Property>')

                        notes_tag = f"<Notes>{' '.join(note_ids)}</Notes>" if note_ids else ""
                        bprops_tag = f"<Properties>{''.join(b_props)}</Properties>" if b_props else ""
                        beats_xml.append(
                            f'<Beat id="{bid}"><Dynamic>MF</Dynamic><Rhythm ref="{rid}" />{notes_tag}{bprops_tag}</Beat>'
                        )
                        voice_beat_ids.append(bid)

                    cursor += desired_ticks
                    if cursor < next_tick:
                        voice_beat_ids.extend(emit_rest_beats(next_tick - cursor))
                        cursor = next_tick
                        pending_hopo_strings.clear()

            voices_xml.append(f'<Voice id="{voice_id}"><Beats>{" ".join(str(x) for x in voice_beat_ids)}</Beats></Voice>')
            clef = "Neutral" if ts.is_percussion else ("F4" if ts.role == "bass" else "G2")
            bars_xml.append(f'<Bar id="{bar_id}"><Clef>{clef}</Clef><Voices>{voice_id} -1 -1 -1</Voices></Bar>')

        sec_xml = ""
        if bar_num in section_by_bar:
            sec_xml = f"<Section><Letter /><Text>{escape(section_by_bar[bar_num])}</Text></Section>"

        # Dynamic per-bar key signature from score.key_map (supports mid-song modulations!)
        kr, km = key_for_bar(bar_num, band_score.key_map, fallback_root="C", fallback_mode="major")
        acc_count, gpif_mode = key_to_gpif_signature(kr, km)
        transpose_as = "Flats" if acc_count < 0 else "Sharps"

        master_bars_xml.append(
            f"""<MasterBar>
<Key><AccidentalCount>{acc_count}</AccidentalCount><Mode>{gpif_mode}</Mode><TransposeAs>{transpose_as}</TransposeAs></Key>
<Time>{ts_num}/{ts_den}</Time>
{sec_xml}
<Bars>{" ".join(bar_ids_for_mb)}</Bars>
</MasterBar>"""
        )

    track_id_list = " ".join(str(i) for i in range(len(band_score.tracks)))
    gpif_xml = f"""<?xml version="1.0" encoding="utf-8"?>
<GPIF>
<GPVersion>7.0.0</GPVersion>
<GPRevision required="12021" recommended="12023">12023</GPRevision>
<Encoding><EncodingDescription>GP7</EncodingDescription></Encoding>
<Score>
<Title>{escape(band_score.title)}</Title>
<SubTitle />
<Artist>{escape(band_score.artist)}</Artist>
<Album />
<Words />
<Music />
<WordsAndMusic />
<Copyright />
<Tabber>Band Tab AI v0.8</Tabber>
<Instructions />
<Notices />
</Score>
<MasterTrack>
<Tracks>{track_id_list}</Tracks>
<Automations>
{"".join(tempo_autos)}
</Automations>
</MasterTrack>
<Tracks>
{"".join(tracks_xml)}
</Tracks>
<MasterBars>
{"".join(master_bars_xml)}
</MasterBars>
<Bars>
{"".join(bars_xml)}
</Bars>
<Voices>
{"".join(voices_xml)}
</Voices>
<Beats>
{"".join(beats_xml)}
</Beats>
<Notes>
{"".join(notes_xml)}
</Notes>
<Rhythms>
{"".join(rhythm_xmls)}
</Rhythms>
<Assets />
<ScoreViews />
</GPIF>
"""

    ET.fromstring(gpif_xml.encode("utf-8"))

    meta = json.dumps({"hasAudio": False, "version": "1.0.0"}, indent=4) + "\n"
    with zipfile.ZipFile(out_file, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("VERSION", "7.0")
        zf.writestr("meta.json", meta)
        zf.writestr("Content/score.gpif", gpif_xml.encode("utf-8"))

    return out_file
