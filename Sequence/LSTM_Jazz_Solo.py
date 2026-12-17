"""
LSTM Jazz Solo: learn a jazz improvisation style from MIDI files and improvise new solos over a chord progression.

How it works
------------
1. Each training MIDI file is split into its roles: a MELODY part (single-note lead line), a CHORD part (e.g. piano),
   a BASS part, and HARMONY parts (used to derive chords where the chord part is silent). Roles are detected
   automatically (detect_parts) and can be corrected per file in data/LSTM_Jazz_Solo/overrides.json.
2. Every 4/4 measure of melody is turned into a sentence of ABSTRACT GRAMMAR values, e.g. "C,0.250 S,0.500,<m2,P-4>":
   the note's role against the chord sounding at that moment (C chord tone, S scale tone, A approach tone, X other,
   R rest), its duration in quarter notes, and the pitch range relative to the previous note. Values do not store
   absolute pitches, so songs in different keys share one vocabulary, and a model trained on them can improvise over
   ANY chord progression.
3. A sequence LSTM learns to predict the next value from the previous ones (windows of TX values cut within each song).
4. To improvise, the model generates values one at a time for each measure of a chord progression until they fill the
   measure; each value is turned into a concrete note that fits the measure's chords.

Files
-----
data/LSTM_Jazz_Solo/settings.toml      settings (training, generation, part detection, ...); override any of them with
                                       LSTM_JAZZ_SOLO_<SECTION>_<KEY> environment variables or a .env file
data/LSTM_Jazz_Solo/midi/              training MIDI files (any number; 4/4 only)
data/LSTM_Jazz_Solo/overrides.json     corrections to detected parts and sections per file: {"file.mid": {"melody": 5, ...}}
models/LSTM_Jazz_Solo.keras            trained model
models/LSTM_Jazz_Solo_vocabulary.json  the grammar values the model was trained on (index i = model output i)
output/lstm_jazz.midi, .wav            generated music

Usage (from the repository root)
-----
python -m Sequence.LSTM_Jazz_Solo                        # train if there is no saved model, then improvise
python -m Sequence.LSTM_Jazz_Solo train                  # train a new model on every file in data/LSTM_Jazz_Solo/midi
python -m Sequence.LSTM_Jazz_Solo generate metheny -m 16 # improvise 16 measures over a training song's chords
python -m Sequence.LSTM_Jazz_Solo generate tunisia --start 33 -m 16 -t 0.6
python -m Sequence.LSTM_Jazz_Solo parts tunisia          # parts detected in a training file (all files without a name)
python -m Sequence.LSTM_Jazz_Solo settings               # every setting: its environment variable, value and source

The abstract grammar and the note generation come from deepjazz (Ji-Sung Kim, 2016), after Gillick, Tang & Keller,
"Machine Learning of Jazz Grammars" (2010).
https://github.com/jisungk/deepjazz
https://github.com/cuthbertLab/music21/issues/1813
https://github.com/jisungk/deepjazz/issues/26
Training data: Lakh MIDI Dataset (https://colinraffel.com/projects/lmd/), cleaned version
https://github.com/imsparsh/lakh-midi-dataset-clean
"""
import argparse, copy, difflib, hashlib, json, os, shutil, statistics, subprocess, sys, tomllib, wave
os.environ.setdefault("KERAS_BACKEND", "jax")  # Must run before keras is imported. Override with KERAS_BACKEND=tensorflow
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path

import numpy
from dotenv import load_dotenv
from mido import MidiFile
from music21 import chord, converter, instrument, interval, meter, midi, note, scale, stream, tempo
from numpy.random import Generator, PCG64DXSM
from keras import ops
from keras.callbacks import Callback, TerminateOnNaN
from keras.layers import LSTM, Dense, Input
from keras.models import Model, load_model
from keras.optimizers import Adam
from keras.utils import plot_model
from tqdm import tqdm

from utils.GPU import InitializeGPU
from utils.TrainingMetricsPlot import PlotModelHistory
from utils.TrainingUtils import CreateCircuitBreakerCallback, CreateTensorBoardCallback

rng = Generator(PCG64DXSM())

# =====================================================================================================================
# Settings
# =====================================================================================================================
# Internal settings are not command-line options. data/LSTM_Jazz_Solo/settings.toml is their single source: every
# setting has its value there, with the measurements behind it, and nowhere else. Two layers:
#   1. settings.toml (committed: the shared configuration). Required, and it must set every setting the app reads;
#      LSTM_JAZZ_SOLO_SETTINGS can point to another file, which then needs every setting too.
#   2. environment variables, also read from a .env file (python-dotenv; not committed: local changes), named
#      LSTM_JAZZ_SOLO_<SECTION>_<KEY>, e.g. LSTM_JAZZ_SOLO_TRAINING_EPOCHS=12 or LSTM_JAZZ_SOLO_GENERATION_BPM=auto.
#      Each one replaces a value from the file, converted to the type of that value (the file says 7, so "12" -> 12).
#      Only settings that are in the file can be set, so a misspelt name is reported, not ignored, with the closest
#      real name suggested. The settings command lists every setting with its variable name, value and source.
# Errors (missing file, missing or unknown setting, bad value) stop the app with a one-line "Settings error: ..." message.
ENV_PREFIX = "LSTM_JAZZ_SOLO_"
SETTINGS_FILE = "data/LSTM_Jazz_Solo/settings.toml"


SETTINGS_SOURCES: dict = {}                   # (section, key) -> where its value came from: "file", ".env" or "environment"


def env_name(section: str, key: str) -> str:
    """The environment variable that overrides [section] key, e.g. training, epochs -> LSTM_JAZZ_SOLO_TRAINING_EPOCHS."""
    return f"{ENV_PREFIX}{section}_{key}".upper()


class SettingsError(ValueError):
    """A problem with the settings: missing file or setting, unknown setting, bad value."""


def _settings_error_hook(kind, error, traceback):
    """When run as a script, a SettingsError prints as one line, wherever it happens (loading, or a setting read later)."""
    if issubclass(kind, SettingsError):
        print(f"Settings error: {error}", file=sys.stderr)
        sys.exit(1)
    sys.__excepthook__(kind, error, traceback)


if __name__ == "__main__":
    sys.excepthook = _settings_error_hook


class _Section(dict):
    """One [section] of the settings. A setting the file doesn't have raises a SettingsError naming it, instead of a KeyError."""
    def __init__(self, path: Path, name: str, values: dict):
        super().__init__(values)
        self.path, self.name = path, name

    def __missing__(self, key):
        raise SettingsError(f"{self.path}: missing setting [{self.name}] {key}")


def _convert(text: str, current):
    """An environment string -> the type of the value it replaces (from settings.toml)."""
    if isinstance(current, bool):
        if text.lower() in ("1", "true", "yes", "on"):
            return True
        if text.lower() in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"expected true or false, got '{text}'")
    if text.lower() == "auto" and (current == "auto" or isinstance(current, (int, float))):
        return "auto"
    if current == "auto":                          # a number setting that the file sets to "auto", e.g. bpm = "auto"
        try:
            return int(text)
        except ValueError:
            return float(text)
    if isinstance(current, int):
        return int(text)
    if isinstance(current, float):
        return float(text)
    return text


def load_settings() -> dict:
    """settings.toml, overridden by the environment and .env (see above).
    Also records where each value came from in SETTINGS_SOURCES, for the settings command."""
    real = set(os.environ)                         # variables set before .env is read: the real environment
    load_dotenv(override=False)                    # .env fills in variables not already set: real environment wins
    env = os.environ
    path = Path(env.get(ENV_PREFIX + "SETTINGS", SETTINGS_FILE))
    if not path.is_file():
        raise SettingsError(f"{path} not found: it holds every setting of the app")
    try:
        with open(path, "rb") as f:
            settings = {name: _Section(path, name, values) for name, values in tomllib.load(f).items()}
    except tomllib.TOMLDecodeError as e:
        raise SettingsError(f"{path}: {e}")
    known = {ENV_PREFIX + "SETTINGS"}
    SETTINGS_SOURCES.clear()
    for section, values in settings.items():
        for key, current in values.items():
            name = env_name(section, key)
            known.add(name)
            SETTINGS_SOURCES[section, key] = "file"
            if name in env:
                try:
                    values[key] = _convert(env[name], current)
                except ValueError as e:
                    raise SettingsError(f"{name}: {e}")
                SETTINGS_SOURCES[section, key] = "environment" if name in real else ".env"
    unknown = sorted(n for n in env if n.startswith(ENV_PREFIX) and n not in known)
    if unknown:
        def hint(n):
            # Compare without the shared prefix, which would make unrelated names look alike
            close = difflib.get_close_matches(n[len(ENV_PREFIX):], [k[len(ENV_PREFIX):] for k in known], n=1, cutoff=0.6)
            return f"{n}: did you mean {ENV_PREFIX}{close[0]}?" if close else n
        raise SettingsError(f"unknown setting {'; '.join(hint(n) for n in unknown)} "
                            f"(run the settings command to list them all)")
    for name in ("paths", "training", "generation", "detection", "quality", "harmony"):
        settings.setdefault(name, _Section(path, name, {}))   # a missing section: its settings report as missing
    return settings


SETTINGS = load_settings()
_P, _T, _G = SETTINGS["paths"], SETTINGS["training"], SETTINGS["generation"]
_D, _Q, _H = SETTINGS["detection"], SETTINGS["quality"], SETTINGS["harmony"]

TRAINING_MIDI = Path(_P["training_midi"])
OVERRIDES_FILE = Path(_P["overrides"])
MODEL_FILE = Path(_P["model"])
VOCABULARY_FILE = Path(_P["vocabulary"])
OUTPUT_MIDI = Path(_P["output"])
MODEL_PLOT = Path("output/LSTM_Jazz_Solo.png")      # architecture diagram written by plot_model() when training

BEATS_PER_MEASURE = 4                       # 4/4 only: measures are found as offset // 4 (not a setting)
TX = _T["window"]
HIDDEN_UNITS = _T["hidden_units"]
LSTM_DROPOUT = _T["dropout"]
LEARNING_RATE = _T["learning_rate"]
BATCH_SIZE = _T["batch_size"]
DEFAULT_EPOCHS = _T["epochs"]
WINDOWS_PER_VALUE = _T["windows_per_value"]
VALIDATION_SHARE = _T["validation_share"]
VALIDATION_BLOCK = _T["validation_block"]
VALIDATION_STRIDE = _T["validation_stride"]
EARLY_STOPPING_PATIENCE = _T["early_stopping_patience"]
MAX_EPOCHS = _T["max_epochs"]
MAX_VALUES_PER_MEASURE = _G["max_values_per_measure"]

MIN_MELODY_NOTES = _D["min_melody_notes"]
MIN_MELODY_SINGLE = _D["min_melody_single"]
MIN_MELODY_MEDIAN_PITCH = _D["min_melody_median_pitch"]
MIN_CHORDS = _D["min_chords"]
MAX_BASS_MEDIAN_PITCH = _D["max_bass_median_pitch"]
MIN_BASS_NOTES = _D["min_bass_notes"]

MAX_OTHER_SHARE = _Q["max_other_share"]
MIN_CHORD_TONE_SHARE = _Q["min_chord_tone_share"]
MAX_CHORD_TONE_SHARE = _Q["max_chord_tone_share"]
MAX_NOTES_PER_MEASURE = _Q["max_notes_per_measure"]

HARMONY_SEGMENT = _H["segment"]
HARMONY_MIN_SHARE = _H["min_share"]
HARMONY_MAX_PITCHES = _H["max_pitches"]
MIN_HARMONY_PITCHES = _H["min_pitches"]


# =====================================================================================================================
# 1. Part roles: which part of a MIDI file is the melody, the chords, the bass
# =====================================================================================================================
@dataclass
class PartInfo:
    index: int
    name: str
    drum: bool
    notes: int          # single notes
    chords: int         # chords (several pitches starting together in one part)
    single: float       # share of notes that sound alone (not together with another note of the same part)
    median: float       # median MIDI pitch of the single notes (60 = middle C)


@dataclass
class PartRoles:
    melody: int
    chords: int | None              # None: no part plays chords; all harmony is derived from the harmony parts
    bass: int | None
    harmony: list[int] = field(default_factory=list)

    def __str__(self):
        return f"melody={self.melody}, chords={self.chords}, bass={self.bass}, harmony={self.harmony}"


def summarize_parts(score) -> list[PartInfo]:
    """Note statistics of every part of a parsed MIDI score, used to detect the parts' roles."""
    infos = []
    for i, p in enumerate(score.parts):
        flat = p.flatten()
        inst = p.getInstrument(returnDefault=True)
        name = p.partName or type(inst).__name__
        drum = (isinstance(inst, instrument.UnpitchedPercussion) or getattr(inst, "midiChannel", None) == 9
                or any(w in name.lower() for w in ("drum", "kit", "perc")))
        notes = [n for n in flat.notes if isinstance(n, note.Note)]
        onsets = Counter(round(float(n.offset), 3) for n in flat.notes)
        single = sum(1 for n in notes if onsets[round(float(n.offset), 3)] == 1)
        infos.append(PartInfo(i, name, drum, len(notes), sum(1 for c in flat.notes if isinstance(c, chord.Chord)),
                              single / max(1, len(flat.notes)),
                              statistics.median([n.pitch.midi for n in notes]) if notes else 0))
    return infos


def detect_parts(score) -> PartRoles:
    """
    Guess the role of each part from its notes:
      melody  -- the part with the most notes among those that play mostly single notes (>= 80%) at or above middle C
      chords  -- the other part playing the most chords (piano or guitar comping)
      bass    -- the lowest part playing mostly single notes
      harmony -- the chord part, the bass, and any other part that plays chords (strings, pads)
    Raises ValueError if no part looks like a melody. Correct wrong guesses in overrides.json.
    """
    infos = [p for p in summarize_parts(score) if not p.drum]
    melody = [p for p in infos if p.notes >= MIN_MELODY_NOTES and p.single >= MIN_MELODY_SINGLE
              and p.median >= MIN_MELODY_MEDIAN_PITCH]
    if not melody:
        raise ValueError("no part looks like a single-note melody")
    mel = max(melody, key=lambda p: (p.notes, p.median))
    others = [p for p in infos if p.index != mel.index]
    chord_parts = [p for p in others if p.chords >= MIN_CHORDS]
    chd = max(chord_parts, key=lambda p: p.chords, default=None)
    basses = [p for p in others if p.notes >= MIN_BASS_NOTES and p.single >= MIN_MELODY_SINGLE
              and 0 < p.median <= MAX_BASS_MEDIAN_PITCH]
    bass = min(basses, key=lambda p: p.median, default=None)
    harmony = [p.index for p in [chd, bass] if p] + [p.index for p in chord_parts if p is not chd]
    return PartRoles(mel.index, chd.index if chd else None, bass.index if bass else None, harmony)


# =====================================================================================================================
# 2. Training sources: MIDI files, overrides
# =====================================================================================================================
@dataclass
class MidiSource:
    path: Path
    roles: PartRoles | None = None          # None: detect
    sections: list | None = None            # [(start, end), ...] in quarter notes, end excluded; None: whole piece

    @property
    def name(self):
        return self.path.name


def find_midi_files(paths) -> list[Path]:
    """Expand files and directories (recursively) into a sorted list of .mid / .midi files."""
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += [f for f in p.rglob("*") if f.suffix.lower() in (".mid", ".midi")]
        elif p.is_file():
            files.append(p)
        else:
            print(f"WARNING: {p} not found")
    return sorted(set(files))


def load_sources(paths, overrides_file=OVERRIDES_FILE) -> list[MidiSource]:
    """MIDI files to train on, with their corrections from overrides.json."""
    overrides = {}
    if overrides_file and Path(overrides_file).is_file():
        overrides = {k: v for k, v in json.loads(Path(overrides_file).read_text()).items() if not k.startswith("_")}
    sources = []
    for f in find_midi_files(paths):
        o = overrides.get(f.name, {})
        roles = None
        if any(k in o for k in ("melody", "chords", "bass", "harmony")):
            roles = o            # completed against the detected roles in resolve_roles()
        sections = [tuple(s) for s in o["sections"]] if "sections" in o else None
        sources.append(MidiSource(f, roles, sections))
    return sources


def resolve_roles(source: MidiSource, score) -> PartRoles:
    """Detected roles with any overridden ones replaced."""
    if isinstance(source.roles, PartRoles):
        return source.roles
    o = source.roles or {}
    try:
        roles = detect_parts(score)
    except ValueError:
        if "melody" not in o:
            raise
        roles = PartRoles(o["melody"], None, None, [])
    for key, value in o.items():
        setattr(roles, key, value)
    if "harmony" not in o:       # keep harmony consistent with overridden chord / bass parts
        roles.harmony = [i for i in dict.fromkeys([roles.chords, roles.bass] + roles.harmony)
                         if i is not None and i != roles.melody]
    return roles


def is_four_four(score) -> bool:
    signatures = [t.ratioString for t in score.flatten().getElementsByClass(meter.TimeSignature)]
    return not signatures or all(s == "4/4" for s in signatures)


# =====================================================================================================================
# 3. MIDI parsing: melody and chords per measure
# =====================================================================================================================
def segment_harmony(part_flats, bass_flat):
    """
    Derive chords where no part plays them, one per HARMONY_SEGMENT (half measure):
      1. weight every pitch class by how long it SOUNDS in the segment, summed over the harmony parts
         (a 16th-note passing tone counts 0.25 at most, a held chord tone the whole segment);
      2. keep the pitch classes sounding at least HARMONY_MIN_SHARE of the segment, strongest first, at most
         HARMONY_MAX_PITCHES;
      3. always keep the bass note sounding longest in the segment (the chord's root or inversion);
      4. skip segments with fewer than MIN_HARMONY_PITCHES pitch classes (no clear chord); extend the previous chord
         when a segment has the same pitch classes.
    Why not music21's chordify(): its slices merge passing notes and chord changes into 5-7 note clusters, which made
    80% of melody notes "chord tones" (65% under real piano chords), so the C / S / A labels lost their meaning.
    Chords are voiced compactly for playback: bass in octave 2, the rest ascending from E3.
    """
    spans = [(float(el.offset), float(el.offset + el.quarterLength), p.midi)
             for pf in part_flats for el in pf.notes for p in el.pitches]
    bass_spans = [(float(n.offset), float(n.offset + n.quarterLength), n.pitch.midi)
                  for n in (bass_flat.notes if bass_flat is not None else []) if isinstance(n, note.Note)]
    song_end = max((e for _, e, _ in spans), default=0.0)
    harmony, previous, seg = stream.Stream(), None, 0.0
    while seg < song_end:
        seg_end = seg + HARMONY_SEGMENT
        weight = {}
        for start, end, m in spans:
            overlap = min(end, seg_end) - max(start, seg)
            if overlap > 0:
                weight[m % 12] = weight.get(m % 12, 0.0) + overlap
        overlaps = [(min(e, seg_end) - max(s, seg), -m, m) for s, e, m in bass_spans if min(e, seg_end) - max(s, seg) > 0]
        bass = max(overlaps)[2] if overlaps else None
        strong = [pc for pc, w in sorted(weight.items(), key=lambda kv: -kv[1]) if w >= HARMONY_MIN_SHARE * HARMONY_SEGMENT]
        if bass is not None:
            strong = [bass % 12] + [pc for pc in strong if pc != bass % 12]
        strong = strong[:HARMONY_MAX_PITCHES]
        if len(strong) >= MIN_HARMONY_PITCHES:
            pcs = frozenset(strong)
            if previous is not None and previous[0] == pcs and previous[1].offset + previous[1].quarterLength == seg:
                previous[1].quarterLength += HARMONY_SEGMENT
            else:
                upper, last = [], 52
                for pc in strong[1:]:
                    last = last + ((pc - last) % 12 or 12)
                    upper.append(last)
                c = chord.Chord([36 + strong[0]] + upper)
                c.quarterLength = HARMONY_SEGMENT
                harmony.insert(seg, c)
                previous = (pcs, c)
        seg = seg_end
    return harmony


def parse_measures(score, roles: PartRoles, sections=None):
    """
    Split a score into measures of melody and chords, keyed by REAL measure number (offset // 4), so a measure in which
    the melody rests can never shift later melody measures against the wrong chords.

    Harmony of each measure, in order of preference: the chord part's chords; chords derived from the harmony parts
    (segment_harmony); the previous measure's last chord (it is still sounding). Derived and carried chords are cut at
    the bar line so the backing does not re-strike them.

    Returns:
    measures -- OrderedDict {measure: [Note / Rest, ...]}, only measures in which the melody plays a single note
    chords   -- OrderedDict {measure: [Chord, ...]}, every measure of the sections that has harmony
    """
    parts = list(score.parts)              # score.parts skips the Metadata element at score[0]
    melody_flat = parts[roles.melody].flatten()
    chord_part = (parts[roles.chords].flatten().getElementsByClass(chord.Chord).stream()
                  if roles.chords is not None else stream.Stream())
    derived_part = segment_harmony([parts[i].flatten() for i in roles.harmony],
                                   parts[roles.bass].flatten() if roles.bass is not None else None)
    if not sections:
        end = melody_flat.highestTime
        sections = [(0, (int(end // BEATS_PER_MEASURE) + 1) * BEATS_PER_MEASURE)]

    measures, chords, last_chord = OrderedDict(), OrderedDict(), None
    for start, end in sections:
        for m in range(int(start // BEATS_PER_MEASURE), int(end // BEATS_PER_MEASURE)):
            m_start, m_end = m * float(BEATS_PER_MEASURE), (m + 1) * float(BEATS_PER_MEASURE)

            def in_measure(s):     # elements STARTING in the measure; beat m_end belongs to the next measure
                return s.getElementsByOffset(m_start, m_end, includeEndBoundary=False, mustBeginInSpan=True)

            measure_chords, trim = list(in_measure(chord_part)), False
            if not measure_chords:
                measure_chords, trim = list(in_measure(derived_part)), True
            if not measure_chords and last_chord is not None:
                carried = copy.deepcopy(last_chord)
                carried.offset = m_start
                measure_chords = [carried]
            if trim:
                measure_chords = [copy.deepcopy(c) for c in measure_chords]
                for c in measure_chords:
                    c.offset = max(float(c.offset), m_start)
                    c.quarterLength = min(float(c.quarterLength), m_end - c.offset)
            if measure_chords:
                chords[m] = measure_chords
                last_chord = measure_chords[-1]

            melody = list(in_measure(melody_flat).notesAndRests)
            for el in melody:
                if el.quarterLength == 0.0:
                    el.quarterLength = 0.25        # zero-length grace notes would break the grammar durations
            if any(isinstance(el, note.Note) for el in melody) and m in chords:
                measures[m] = melody
    return measures, chords


# =====================================================================================================================
# 4. Abstract grammar: melody measure <-> values  (after deepjazz)
# =====================================================================================================================
def is_scale_tone(c, n) -> bool:
    """Is note n in the major (major chord) or Dorian (otherwise) scale built on chord c?"""
    scale_type = scale.MajorScale() if c.quality == "major" else scale.DorianScale()
    return n.name in {p.name for p in scale_type.derive(c).getPitches()}


def is_approach_tone(c, n) -> bool:
    """Is note n a half step above or below one of chord c's tones?"""
    for p in c.pitches:
        for q in (p.transpose(1), p.transpose(-1)):
            if n.name in (q.name, q.getEnharmonic().name):
                return True
    return False


def is_chord_tone(c, n) -> bool:
    return n.name in (p.name for p in c.pitches)


def parse_melody(measure_notes, measure_chords) -> str:
    """
    One measure of melody -> its abstract grammar, e.g. "C,0.250 S,0.500,<m2,P-4> R,0.250".
    Each value: type (C chord / S scale / A approach / X other tone, R rest), duration in quarter notes, and for notes
    after the first, the range <upper, lower> (the interval from the previous note, +- a minor third).

    In music theory, what a measure has a fixed amount of is time, not notes.
    What's fixed: the beats. The time signature sets how long every measure lasts. In 4/4, which this app requires, every measure is 4 quarter-note beats. 
    Those 4 beats can be filled any way you like:
    - 1 whole note → 1 note
    - 4 quarter notes → 4 notes
    - 8 eighth notes → 8 notes
    - 16 sixteenth notes → 16 notes
    - or any mix of notes and rests, e.g. a half note, a quarter rest and two eighth notes → 4 events

    So the number of notes in a measure depends entirely on the rhythm. A slow ballad might hold a single long note for a whole measure, while a bebop run can pack in 16 or more. Triplets and faster notes go beyond that.
    "Value" is the app's word, not a music-theory term. It comes from deepjazz's grammar: one value is one note or rest of the melody, with its role against the chord (C, S, A, X or R), its length, and the interval range. Confusingly, music theory has a similar term: a note value is a note's duration type (whole, half, quarter, eighth). In music-theory terms, "values per measure" here just means notes and rests per measure.

    In the 19 training files:
    - On average: 6.8 values per measure; the median is 7.
    - The range: 1 to 24. The middle 80% of measures have 2 to 12.
    - By song, it varies with style and tempo: Pat Metheny's solo averages 10.7, Spyro Gyra 10.4, A Night in Tunisia 9.4, while Chick Corea's Smokescreen averages 3.4 and George Benson's Turn Your Love Around 3.2.

    That's why I describe the window in measures only as an average. 45 values is "about 6½ measures" of typical melody in this data, but it could be under 3 measures of fast sixteenth notes or 20+ measures of long held notes. It's also why generation doesn't produce a fixed number of values per measure: it keeps adding values until their lengths add up to the 4 beats.

    window length of "values". The unit of the values is notes or rests, not beats or seconds.
    What a "value" is. The app turns each melody note or rest into one item of the abstract grammar, and each item is one "value" (machine-learning texts call these "tokens"). 
    For example, this piece of a measure:

    C,0.250   S,0.500,<m2,P-4>   R,0.250

    holds 3 values:
    1. C,0.250: a Chord tone lasting 0.25 beats (a 16th note).
    2. S,0.500,<m2,P-4>: a Scale tone lasting half a beat (an 8th note), whose pitch lies between a minor second above and a perfect fourth below the previous note.
    3. R,0.250: a Rest lasting a 16th note.

    So a value is one event in the melody: its role against the chord, its length, and (for notes after the first) how far it may move from the previous note.

    45 values in time (window = 45 in settings.toml). That depends on the notes. Forty-five 16th notes last 11.25 beats (under 3 measures); forty-five half notes last 90 beats (22½ measures). 
    In the current training data a measure holds about 6.8 values on average, so 45 values is about 6½ measures of typical melody. 
    Fast bebop passages cover less time; slow ballad passages cover more.

    How this connects to the LSTM's steps. One value is one LSTM step:

    1. The value goes in as a one-hot vector.
    2. The four gates update the 64-number memory (c and h).
    3. The Dense layer predicts the next value.

    A window of 45 values is therefore 45 steps, and the model's "memory distance" is counted in notes, not time. For something at step 1 (say, the phrase started on a high chord tone) to influence the prediction at step 45, it has to survive 44 memory updates: at each one, the forget gate decides how much of each memory slot to keep. 
    The LSTM was designed so information can survive many such updates, unlike simpler RNNs, where it fades within a few steps. In practice its useful memory spans tens to a few hundred steps. 
    That's what is meant by "practical memory": 45 steps is comfortably inside that range, so the window length, not the LSTM, sets the limit on how much context the model learns from.

    The same counting applies when generating: a measure is complete after about 7–10 steps, one per note or rest, however long those notes are.    
    """
    measure = copy.deepcopy(measure_notes)
    chords = copy.deepcopy(measure_chords)
    measure.removeByNotOfClass([note.Note, note.Rest])
    chords.removeByNotOfClass([chord.Chord])
    measure_start = measure[0].offset - (measure[0].offset % BEATS_PER_MEASURE)
    values, prev_note = [], None
    for nr in measure:
        try:
            last_chord = [c for c in chords if c.offset <= nr.offset][-1]
        except IndexError:                  # no chord yet at this note: use the measure's first chord
            chords[0].offset = measure_start
            last_chord = [c for c in chords if c.offset <= nr.offset][-1]
        if isinstance(nr, note.Rest):
            kind = "R"
        elif nr.name in last_chord.pitchNames:
            kind = "C"
        elif is_scale_tone(last_chord, nr):
            kind = "S"
        elif is_approach_tone(last_chord, nr):
            kind = "A"
        else:
            kind = "X"
        value = "%s,%.3f" % (kind, nr.quarterLength)
        if isinstance(nr, note.Note):
            if prev_note is not None:
                dist = interval.Interval(noteStart=prev_note, noteEnd=nr)
                value += ",<%s,%s>" % (interval.add([dist, "m3"]).directedName, interval.subtract([dist, "m3"]).directedName)
            prev_note = nr
        values.append(value)
    return " ".join(values)


def _scale_tone(last_chord):
    scale_type = scale.MajorScale() if last_chord.quality == "major" else scale.WeightedHexatonicBlues()
    names = sorted({p.name for p in scale_type.derive(last_chord).getPitches()})
    octave = rng.choice([p.octave for p in last_chord.sortAscending().pitches])
    return note.Note("%s%s" % (rng.choice(names), octave))


def _first_note(kind, last_chord):
    if kind == "C":
        return note.Note(rng.choice([p.nameWithOctave for p in last_chord.pitches]))
    if kind == "S":
        return _scale_tone(last_chord)
    return _scale_tone(last_chord).transpose(int(rng.choice([1, -1])))      # A / X: approach tone


def unparse_grammar(grammar: str, measure_chords, sequential: bool = True):
    """
    Abstract grammar + the measure's chords -> concrete notes and rests (offsets relative to the measure start).

    sequential -- True: each element starts where the previous one ends (no overlapping notes, first note on the beat;
                  rebuilds real melodies' start times exactly in 46% of cases against 5%). False: each element starts at
                  its own end (deepjazz's placement): a long note followed by a short one overlaps it.
    Notes are drawn at random among the pitches that match the value's type within its <range> from the previous note;
    if none matches, the previous note +- a whole step.
    """
    elements, position, prev = stream.Voice(), 0.0, None
    tests = {"C": is_chord_tone, "S": is_scale_tone}
    for value in grammar.split(" "):
        terms = value.split(",")
        duration = float(terms[1])
        if sequential:
            start, position = position, position + duration
        else:
            position += duration
            start = position
        if terms[0] == "R":
            elements.insert(start, note.Rest(quarterLength=duration))
            continue
        try:
            last_chord = [c for c in measure_chords if c.offset <= start][-1]
        except IndexError:
            measure_chords[0].offset = 0.0
            last_chord = [c for c in measure_chords if c.offset <= start][-1]
        if len(terms) == 2 or prev is None:          # first note: no range, pick from the chord / scale
            n = _first_note(terms[0], last_chord)
            if not n.octave or n.octave < 4:
                n.octave = 4
        else:
            i1, i2 = interval.Interval(terms[2].replace("<", "")), interval.Interval(terms[3].replace(">", ""))
            lower, upper = (i2, i1) if i1.cents > i2.cents else (i1, i2)
            low, high = interval.transposePitch(prev.pitch, lower), interval.transposePitch(prev.pitch, upper)
            test = tests.get(terms[0], is_approach_tone)
            candidates = [note.Note(low.transpose(i).simplifyEnharmonic()) for i in range(int(high.ps - low.ps + 1))]
            candidates = [c for c in candidates if test(last_chord, c)]
            different = [c for c in candidates if c.nameWithOctave != prev.nameWithOctave]
            if len(candidates) > 1 and different:
                n = rng.choice(different)
            elif candidates:
                n = candidates[0]
            else:
                n = prev.transpose(int(rng.choice([-2, 2])))      # int(): music21 rejects numpy integers
            if not n.octave or n.octave < 3:
                n.octave = 3
        n.quarterLength = duration
        elements.insert(start, n)
        prev = n
    return elements


def prune_grammar(grammar: str) -> str:
    """Round every duration up or down (at random) to a multiple of a 16th note."""
    out = []
    for value in grammar.split(" "):
        terms = value.split(",")
        if len(terms) > 1:
            d, up = float(terms[1]), rng.choice([-1, 1])
            terms[1] = str(d - d % 0.25 + (0.25 if up >= 0 else 0.0))
        out.append(",".join(terms))
    return " ".join(out)


def prune_notes(notes):
    """Remove the second of two consecutive identical notes."""
    notes = list(notes)
    for n1, n2 in zip_longest(*[iter(list(notes))] * 2):
        if isinstance(n1, note.Note) and isinstance(n2, note.Note) and n1.nameWithOctave == n2.nameWithOctave:
            notes.remove(n2)
    return notes


def clean_up_notes(notes):
    """No zero-length notes, no two notes starting together."""
    drop = set()
    for i, m in enumerate(notes):
        if m.quarterLength == 0.0:
            m.quarterLength = 0.25
        if i < len(notes) - 1 and m.offset == notes[i + 1].offset and isinstance(notes[i + 1], note.Note):
            drop.add(i + 1)
    return [m for i, m in enumerate(notes) if i not in drop]


def value_beats(value: str) -> float:
    """Duration of a grammar value in quarter notes: "S,0.250,<m2,P-4>" -> 0.25."""
    return float(value.split(",")[1])


# =====================================================================================================================
# 5. Corpus: songs -> grammar values -> vocabulary -> training windows
# =====================================================================================================================
@dataclass
class Song:
    name: str
    measures: list[int]          # real measure numbers with melody
    grammars: list[str]          # one grammar string per measure
    chords: OrderedDict          # {measure: [Chord, ...]} for every measure with harmony (for improvising over)

    def values(self, measure_indices=None) -> list[str]:
        idx = range(len(self.grammars)) if measure_indices is None else sorted(measure_indices)
        return [v for i in idx for v in self.grammars[i].split(" ")]


def load_song(source: MidiSource, verbose=True) -> Song | None:
    """Parse one MIDI file into a Song; None (with a reason) if it can't be used."""
    try:
        score = converter.parse(str(source.path))
    except Exception as e:
        print(f"  skip {source.name}: cannot parse ({type(e).__name__})")
        return None
    if not is_four_four(score):
        print(f"  skip {source.name}: not entirely in 4/4")
        return None
    try:
        roles = resolve_roles(source, score)
    except ValueError as e:
        print(f"  skip {source.name}: {e} (set its parts in {OVERRIDES_FILE})")
        return None
    measures, chords = parse_measures(score, roles, source.sections)
    if not measures:
        print(f"  skip {source.name}: no melody measures with harmony")
        return None
    grammars = []
    for m, notes in measures.items():
        mv, cv = stream.Voice(), stream.Voice()
        for n in notes:
            mv.insert(n.offset, n)
        for c in chords[m]:
            cv.insert(c.offset, c)
        grammars.append(parse_melody(mv, cv))
    song = Song(source.name, list(measures), grammars, chords)
    if verbose:
        print(f"  {source.name}: {roles}; {len(measures)} measures, {len(song.values())} values")
    return song


def song_problems(song: Song) -> list[str]:
    """Reasons a parsed song would teach the model noise rather than jazz phrasing (empty list: fine)."""
    kinds = Counter(v[0] for v in song.values() if v[0] != "R")
    n = sum(kinds.values())
    if not n:
        return ["no notes"]
    problems = []
    if kinds["X"] / n > MAX_OTHER_SHARE:
        problems.append(f"{kinds['X'] / n:.0%} of melody notes fit neither chord nor scale (max {MAX_OTHER_SHARE:.0%}): "
                        f"the chords probably don't match the melody")
    if not MIN_CHORD_TONE_SHARE <= kinds["C"] / n <= MAX_CHORD_TONE_SHARE:
        problems.append(f"{kinds['C'] / n:.0%} chord tones (expected {MIN_CHORD_TONE_SHARE:.0%}-{MAX_CHORD_TONE_SHARE:.0%})")
    if n / len(song.grammars) > MAX_NOTES_PER_MEASURE:
        problems.append(f"{n / len(song.grammars):.1f} notes per measure (max {MAX_NOTES_PER_MEASURE}): "
                        f"probably an arpeggio or accompaniment part, not a melody")
    return problems


class Vocabulary:
    """
    The grammar values a model was trained on, sorted; index i is output i of the model.
    Saved next to the model. The file holds only the values and their fingerprint, so retraining on the same data
    writes identical bytes (and is skipped altogether when the file already has them). The fingerprint is also stored
    in the model (as its name), so a model and a vocabulary from different training runs are detected.

    861 is the number of different grammar values in the 19 training files. That makes it the size of the vocabulary.
    The training melodies contain 12,203 values in total, one per note or rest. Most of those are repeats: the same kind of note with the same length and the same interval range comes up again and again. Counting each distinct one once leaves 861.
    Why there are so many: each value combines three parts, and the combinations multiply:
    - Type: C (chord tone), S (scale tone), A (approach tone), X (other), R (rest).
    - Duration: 46 different lengths occur.
    - Interval range (notes only): how far the pitch may move from the previous note, e.g. <m2,P-4>.

    By type: 319 chord tones, 216 scale tones, 165 approach tones, 116 other notes and 45 rests. Leaving out the interval range, there are only 152 distinct type-and-duration combinations. That's what the coarse score uses.

    Where 861 appears in the model:
    - The input: each value goes in as a vector of 861 numbers, all zeros except a single 1 at the value's position in the vocabulary.
    - The output: at every step, the model gives 861 probabilities, one per possible next value.
    - The weights:
        - Each LSTM gate's input weights W are 861 × 64, so 55,104 per gate.
        - The Dense layer has 64 × 861 weights plus 861 biases = 55,965.

    861 is not a magic or fixed number. It depends on the training files: add or remove a song and new values appear or old ones disappear. The model's size changes with it, which is why a change of training files always needs a new model and a new vocabulary file.
    """
    def __init__(self, values):
        self.values = sorted(set(values))
        self.index = {v: i for i, v in enumerate(self.values)}
        self.fingerprint = hashlib.sha256("\n".join(self.values).encode()).hexdigest()[:16]

    def __len__(self):
        return len(self.values)

    def save(self, path=VOCABULARY_FILE) -> bool:
        """Write the file unless it already holds exactly this vocabulary. Returns True if it was written."""
        text = json.dumps({"fingerprint": self.fingerprint, "values": self.values}, indent=1) + "\n"
        path = Path(path)
        if path.is_file() and path.read_text() == text:
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return True

    @classmethod
    def load(cls, path=VOCABULARY_FILE):
        data = json.loads(Path(path).read_text())
        vocab = cls(data["values"])
        if vocab.fingerprint != data["fingerprint"]:
            raise ValueError(f"{path} has been modified: retrain")
        return vocab


def validation_measures(n: int) -> set[int]:
    """About VALIDATION_SHARE of n measures in blocks of VALIDATION_BLOCK, spread through the song (deterministic)."""
    n_val = round(n * VALIDATION_SHARE)
    if n_val < 2:
        return set()
    blocks = max(1, round(n_val / VALIDATION_BLOCK))
    size = max(2, round(n_val / blocks))
    held = set()
    for b in range(blocks):
        start = min(max(int(n / blocks * (b + 0.5) - size / 2), 0), n - size)
        held.update(range(start, start + size))
    return held


def make_windows(sequences, vocab: Vocabulary, m: int = None, stride: int = None):
    """
    One-hot training windows of TX values, cut WITHIN each sequence (never across two songs).
    m      -- number of random windows, drawn from the sequences in proportion to their length
    stride -- instead: every `stride` values from the start of each sequence (deterministic, for validation)
    X[i, 0] is zeros (the "start" input, as at the start of generation); X[i, t] = value t; Y[i, t] = value t + 1.

    The window length (window = 45 in settings.toml) only affects training. It changes nothing about the model's structure, and generation doesn't use it.

    What it doesn't affect:

    The weights. The LSTM's 237,056 and the Dense layer's 55,965 weights don't depend on the length; the same weights are applied at every step, however many steps there are. 
    That's why the new graph has no fixed length, and why a model trained on 45-value windows can generate one value at a time.
    The vocabulary, the model file, generation. Generation steps through values one by one until a measure is full (at most 50, a separate setting). It never forms a 45-value window.

    What it does affect (all during training):

    The context the model learns from. Each window starts from an empty memory, so the length is the longest stretch of music whose patterns the model can learn as one connected sequence. 
    45 values is about 6½ measures in the current data (12,203 values over 1,797 measures, about 6.8 per measure).
    How far learning reaches back. Training corrects predictions by tracing errors backwards through the window's steps, so longer windows let the model learn how earlier notes should influence later ones.
    Cost per epoch. The number of windows per epoch is set by the amount of music (3,471), not by the length. So each epoch processes windows × length values: doubling the length doubles the work per epoch.
    The right number of epochs. Longer windows mean each value is seen more often per epoch, so the measured best of 8 epochs holds for length 45 only. After changing the length, the epochs need re-measuring (early_stopping = true does that automatically).

    What should decide the length of the window:

    Musical phrase length. Jazz phrases typically span 2–4 measures, about 14–28 values here. Windows much shorter than a phrase can't teach phrasing.
    How much context generation uses. Generation currently starts every measure with an empty memory and stops after about 7–10 values, so it never draws on more than about one measure of context. 
    Even so, shorter windows don't help: measured on held-out measures scored the way generation works (see the window comment in settings.toml), windows under 20 are clearly worse, and 45-60 are best. 
    Longer windows also predict better with context carried across measures, which generation doesn't use yet; an earlier test of carrying the memory across measures was inconclusive (slightly worse on the Metheny file, slightly better on A Night in Tunisia).
    Song length. Windows are cut within each song, so a song shorter than the window (plus one value) can't be used. Today's shortest song has 219 values, so 45 is safe, but very long windows would start excluding short songs.
    Overlap. The amount of music is fixed, so longer windows don't add information; they overlap more.
    Memory. The training arrays are one-hot: windows × length × 861 values, twice (inputs and targets). At 45 that's about 1 GB; at 120, 2.5-3 GB.
    The LSTM's practical memory. LSTMs handle sequences of a few hundred steps, so 45 is well within range and isn't the limiting factor.    
    """
    sequences = [s for s in sequences if len(s) > TX]
    if stride:
        starts = [(s, i) for s in sequences for i in range(0, len(s) - TX + 1, stride)]
    else:
        lengths = numpy.array([len(s) - TX for s in sequences], dtype=float)
        picks = rng.choice(len(sequences), size=m, p=lengths / lengths.sum())
        starts = [(sequences[k], int(rng.integers(0, len(sequences[k]) - TX))) for k in picks]
    X = numpy.zeros((len(starts), TX, len(vocab)), dtype=numpy.float32)
    Y = numpy.zeros_like(X)
    for i, (seq, start) in enumerate(starts):
        for j, v in enumerate(seq[start:start + TX]):
            if j:
                X[i, j, vocab.index[v]] = 1
                Y[i, j - 1, vocab.index[v]] = 1
    return X, Y


# =====================================================================================================================
# 6. Model
# =====================================================================================================================
def build_model(n_values: int, name: str) -> Model:
    """
    Sequence LSTM: one-hot values in, at every step a softmax over all values for the NEXT value out.
    One LSTM layer over the whole window computes exactly what an explicit loop of shared per-step layers computes, for any window length, with a single output.
    The layers are applied to all steps in one call and keeps the results in one tensor.
    A step is one use of the LSTM layer: there's one layer, used once per value. A step is one application of that layer to one value.
    The layer is the set of weights: the four gates' W, U and b, 237,056 numbers in all. There's exactly one LSTM layer in the model.
    Training model: One LSTM(return_sequences=True) over the whole window, with the Dense layer applied at every step; *one output*
    Training a 45-value window applies the same layer 45 times in a row, with the same weights each time; only the inputs (x, and the memory c, h from the previous step) change.

    The weights are updated after every batch of windows, not after each window. A batch is 32 windows (batch_size = 32 in settings.toml).

    What happens in one batch:

    1. Keras takes 32 windows. It doesn't run them one after another: it stacks them and runs all 32 side by side, each with its own memory (c, h), all starting from zeros.
    2. The LSTM runs its 45 steps. At each step it processes the current value of all 32 windows at once, using the same W, U and b for every window and every step.
    3. The loss is averaged over all 32 × 45 = 1,440 predictions.
    4. Backpropagation works out one correction per weight from all 1,440 predictions together, and Adam applies it. This is the only point where the weights change.

    Then the next 32 windows run with the updated weights.

    Over a whole training run:
    - One epoch is 3,471 windows, so 3,471 ÷ 32 = 109 batches. The last batch has only 15 windows.
    - That's 109 weight updates per epoch.
    - 8 epochs gives 872 updates in total.

    Window length: Any length; 45 is only a setting
    Initial memory: Implicit zeros, no extra inputs
    Loss: Mean over the steps
    Inference: No separate model: a one-step LSTM gets copies of the trained weights, and a Python loop picks or samples each value, stopping once the measure is full    

    #values: 861
    LSTM weights: 237,056
    Dense weights: 55,965
    Total:        293,021

    "64 units" means the LSTM's memory is a list of 64 numbers. Everything the model knows about the music so far, at any moment, has to fit into those 64 numbers.

    What the layer carries from step to step:
    At each step (each grammar value), the LSTM holds two vectors of 64 numbers:
    - c, the cell state: the long-term memory, which can carry information across many steps.
    - h, the hidden state: what the layer outputs at this step, a 64-number summary that's passed to the next step and to the Dense layer.

    These are the a, c boxes in the diagrams earlier (a is Keras's old name for h). "64 units" is the length of both vectors.

    What happens at one step:
    Inputs: the current value as a one-hot vector x (861 numbers, all zero except one), and the previous h and c. The layer computes four "gates", each a vector of 64 numbers:

    Gate	    Formula	                    Meaning
    forget f	σ(W_f·x + U_f·h + b_f)	    for each of the 64 memory slots, how much of the old memory to keep (0 to 1)
    input i	    σ(W_i·x + U_i·h + b_i)	    how much new information to write
    candidate g	tanh(W_g·x + U_g·h + b_g)	the new information itself
    output o	σ(W_o·x + U_o·h + b_o)	    how much of the memory to show as output

    Then: c_new = f × c + i × g (keep part of the old memory, add part of the new), and h_new = o × tanh(c_new). 
    Finally the Dense layer turns those 64 numbers into 861 probabilities, one per possible next value. Each of the 861 grammar values has its own learned set of 4 × 64 numbers describing how it should change the memory.

    Per step there are two kinds of 64-number vectors:

    1. Memory: 2 vectors, carried from step to step

    - c, the cell state (long-term memory)
    - h, the hidden state (the step's output, also fed back in)

    2. Gates: 4 vectors, computed fresh at every step and then discarded

    - f, the forget gate
    - i, the input gate
    - g, the candidate (the new information)
    - o, the output gate

    One step, in order:
                Vectors	                                            Size
    In	        the current value x	                                861 (one-hot)
                previous memory c, h	                            2 × 64
    Computed	gates f, i, g, o, each from x and the previous h	4 × 64 (temporary)
    Out	        new c = f × c + i × g	                            64
                new h = o × tanh(new c)	                            64
                prediction from the Dense layer, using the new h	861

    So each step involves six 64-number vectors: the 2 memory vectors (old values in, new values out) and the 4 gates in between. Only the 2 memory vectors survive to the next step.
    What is meant by "the four gates update the memory": the gates decide how c and h change, slot by slot.
    - f keeps or erases each slot of the old c.
    - i and g decide what to write into it.
    - o decides how much of the new c shows in h.
    They work element by element: slot 17 of f controls slot 17 of c, and so on. That's why every gate has exactly 64 numbers, one per memory slot.    
    
    Where the 237,056 weights come from:
    Each gate has three sets of weights:
    W: input to gate, 861 × 64 = 55,104;
    U: previous h to gate, 64 × 64 = 4,096;
    b: a bias, 64.

    That's 59,264 per gate, and with four gates 237,056.

    Why 64:
    The number is the size of a bottleneck: the model has to compress the musical context into 64 numbers before predicting among 861 values.
    - Too small, and it can't hold enough context.
    - Too large, and it has room to memorise the training music instead of learning general patterns.

    What does "one output" mean:
    The LSTM runs over the whole window and returns its state at every step (return_sequences=True). The Dense layer is applied to each step's state, so one output tensor of shape (batch, steps, 861) holds all the steps' predictions together:
    - Targets are one array, (batch, window, N), in the same layout as the inputs. No swapaxes, no list.
    - One loss, the average over the steps.
    - One set of metrics, loss and val_loss, so monitoring and TensorBoard are straightforward.
    - plot_model shows three layers: input, LSTM, Dense.
    - Any window length works, because nothing in the graph is tied to a number of steps.

    """
    x = Input(shape=(None, n_values), name="values")
    h = LSTM(HIDDEN_UNITS, return_sequences=True, dropout=LSTM_DROPOUT, name="lstm")(x)
    y = Dense(n_values, activation="softmax", name="next_value")(h)
    model = Model(x, y, name=name)
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE, weight_decay=0.01), loss="categorical_crossentropy")
    return model

def model_name(vocab: Vocabulary) -> str:
    return f"LSTM_Jazz_Solo_{vocab.fingerprint}"

class CoarseValidation(Callback):
    """
    After every epoch: -log P(type and duration of the true next value) on the validation windows, ignoring the
    interval part of the values, stored in logs["val_coarse_nll"] for early stopping. Keras's val_loss scores exact
    values, and many values in held-out measures never occur in the training measures, so val_loss rises from the first
    epoch whatever the model learns. Must come BEFORE the callbacks that read the score (Keras runs them in list order).
    """
    def __init__(self, X, Y, vocab: Vocabulary):
        super().__init__()
        keys = sorted({",".join(v.split(",")[:2]) for v in vocab.values})
        self._G = numpy.zeros((len(vocab), len(keys)), dtype=numpy.float32)
        for i, v in enumerate(vocab.values):
            self._G[i, keys.index(",".join(v.split(",")[:2]))] = 1
        self._X, self._target = X, Y @ self._G
        self._mask = self._target.sum(-1) > 0

    def on_epoch_end(self, epoch, logs=None):
        P = self.model.predict(self._X, verbose=0) @ self._G
        logs["val_coarse_nll"] = float(-numpy.log(numpy.clip((P * self._target).sum(-1)[self._mask], 1e-6, None)).mean())


def train(songs: list[Song], epochs: int = None, early_stopping: bool = False, verbose: int = 0):
    """
    Train a new model on the songs, save it and its vocabulary.

    Window length and epochs (Dec 2026): window = 45, 8 epochs. Measured on all 19 files with the phase 1 split below
    (~15% of every song's measures held out), each window length with early stopping finding its own best epoch, 5 seeds.
    Scored on the same held-out measures for every length, by -log P(type and duration of the true next value), with
    each measure started from an empty memory as in generation ("measure"), and running through each held-out block
    without resetting ("context"); lower is better:
      window   best epochs (5 seeds)   median   measure        context   seconds per run (CPU)
         5     16, 16, 16, 17, 18        16     3.569 ±0.016    3.782        24
        10     16, 18, 20, 20, 25        20     3.069 ±0.032    3.447        34
        15     15, 17, 22, 24, 28        22     2.933 ±0.025    3.215        46
        20     13, 17, 18, 20, 20        18     2.915 ±0.023    3.034        52
        30      8,  9, 11, 11, 13        11     2.878 ±0.012    2.768        52
        45      7,  7,  8,  9, 11         8     2.859 ±0.013    2.741        72
        60      7,  7,  8,  8,  9         8     2.859 ±0.015    2.731        84
        90      6,  7,  7,  7,  8         7     2.870 ±0.010    2.752       128
    45 and 60 tie and beat 30 by about 0.02 (on 4 of 5 seeds, compared seed by seed); 45 is faster and uses less memory.
    Script and raw results: data/LSTM_Jazz_Solo/scripts/window_length_experiment.py and window_length_results.jsonl.

    Number of epochs: by default a fixed DEFAULT_EPOCHS, the optimum measured on held-out measures. With early_stopping:
      phase 1 holds out ~15% of every song's measures (whole measures, in blocks), trains on the rest and finds the
      epoch with the best validation score (CoarseValidation), stopping after EARLY_STOPPING_PATIENCE epochs without
      improvement (at most `epochs`, default MAX_EPOCHS); phase 2 restarts from the same initial weights and trains on
      all measures for that many epochs.

    Training runs in two phases, because the app has to work out how many epochs to train before it trains the model it keeps.
    Phase 1: Picks the number of epochs. Some measures are held out, and the model trains on the rest. After each epoch, the app scores how well the model predicts the held-out measures. 
            That score is the val_coarse_nll you saw: the lower it is, the better the model guesses the note type and duration in music it hasn't seen. Once the score has stopped improving for a few epochs, training stops and the app notes the best epoch. 
            On all 19 files with window = 45 that came out at 8 epochs (median of 5 seeds). The maximum number of epochs and how long it waits are max_epochs and early_stopping_patience in settings.toml.
            Off by default: early_stopping = false in settings.toml. A normal train skips it and trains on all measures for the fixed 8 epochs, which phase 1 measured on these 19 files with window = 45. 
            Phase 1, with its TensorBoard run and LSTM_Jazz_Solo_phase1_history.png, only happens if you set early_stopping = true. That's worth doing after you change the training files or the model settings, so the number of epochs gets measured again.
    Phase 2: Trains the model you keep. A fresh model trains on all the measures, held-out ones included, for the number of epochs phase 1 found. 
             This model is saved to models/LSTM_Jazz_Solo.keras. Phase 1 can't simply be reused, because it never saw the held-out measures. 
             With only 19 songs, that would waste training data.

    Why the score is "coarse": I first tried Keras's usual val_loss on the exact notes, and it always picked epoch 1. 
    The exact values (note type, duration and interval range together) are so specific that many held-out ones never appear in the training measures, 
    so the loss started rising almost immediately. Scoring only the type and duration reflects whether the model is actually learning the rhythm and the kind of notes.

                                                What it's computed on	            Used for
    loss (cross-entropy on the exact values)	the training windows	            learning: Adam changes the weights to make it smaller, in phase 1 and phase 2 alike
    val_coarse_nll	                            the held-out measures, phase 1 only	judging: after each epoch, it decides whether training should continue; it never changes a weight

    That's why phase 1's plot has two panels and phase 2's has one. In phase 1, the model learns from the training measures while being judged on the held-out ones. 
    Phase 2 has no held-out measures, since it trains on everything, so there's nothing to judge it on, and it just runs the number of epochs phase 1 found.
    
    Why training uses the exact values: generation needs them. When the model picks the next value, it has to choose the type, the duration and the interval range, e.g. S,0.500,<m2,P-4>. 
                                        The interval range is what places the pitch. A model trained only on type and duration would never learn where the melody moves.
    
    Why the stopping score is coarse: the exact version didn't work as a stopping signal. Keras's usual val_loss, which is the same cross-entropy on the held-out measures, always picked epoch 1. 
                                      The vocabulary includes every value from every song, but some values occur only in the held-out measures. 
                                      Training never sees them, so it keeps pushing their probability towards zero, and each time one comes up in the held-out music, its −ln p grows. 
                                      Those few rare values make the exact score rise almost from the start, even while the model is getting better at the music overall.
    
    The coarse score groups the 861 values into their 152 type-and-duration combinations. Nearly all of those combinations occur in the training measures. 
    So it measures what early stopping needs: whether the model is still getting better at the rhythm and kinds of notes in music it hasn't seen, or has started memorising.
    The window experiment recorded the exact score too, so the two can be compared. Both rank the window lengths the same way (exact: 4.524 at 30, 4.486 at 45, 4.480 at 60). 
    The coarse one is simply the more reliable signal for when to stop.

    The two plots:
    LSTM_Jazz_Solo_phase1_history.png shows the training loss next to the held-out score. The epoch where the red curve bottoms out is the one phase 2 uses. If the red curve keeps falling all the way to the last epoch, MAX_EPOCHS is too low.
    LSTM_Jazz_Solo_history.png shows phase 2's training loss only, because nothing is held out by then.
    """
    vocab = Vocabulary(v for s in songs for v in s.values())
    corpus = sum(len(s.values()) for s in songs)
    m = max(60, round(corpus * WINDOWS_PER_VALUE))
    print(f"Training on {len(songs)} songs: {sum(len(s.grammars) for s in songs)} measures, {corpus} values, "
          f"{len(vocab)} distinct values, {m} windows of {TX} per epoch")
    model = build_model(len(vocab), model_name(vocab))
    model.summary()
    MODEL_PLOT.parent.mkdir(parents=True, exist_ok=True)
    plot_model(model, to_file=str(MODEL_PLOT), show_shapes=True, show_dtype=True, show_layer_names=True, rankdir="TB",
               expand_nested=True, show_layer_activations=True)
    initial = model.get_weights()
    if early_stopping:
        train_seqs, val_seqs = [], []
        for s in songs:
            held = validation_measures(len(s.grammars))
            train_seqs.append(s.values(set(range(len(s.grammars))) - held))
            if held:
                val_seqs.append(s.values(held))
        Xv, Yv = make_windows(val_seqs, vocab, stride=VALIDATION_STRIDE)
        if len(Xv):
            X, Y = make_windows(train_seqs, vocab, m=round(m * (1 - VALIDATION_SHARE)))
            history = model.fit(X, Y, epochs=epochs or MAX_EPOCHS, batch_size=BATCH_SIZE, verbose=verbose,
                                callbacks=[CoarseValidation(Xv, Yv, vocab), CreateTensorBoardCallback("LSTM_Jazz_Solo_phase1"),
                                           TerminateOnNaN(),
                                           CreateCircuitBreakerCallback("val_coarse_nll", "min", EARLY_STOPPING_PATIENCE)])
            scores = history.history["val_coarse_nll"]
            epochs = int(numpy.argmin(scores)) + 1
            print(f"Phase 1: best validation score {min(scores):.3f} at epoch {epochs} of {len(scores)}")
            PlotModelHistory("LSTM Jazz Solo - phase 1 (training measures vs held-out measures)", history,
                             to_file="output/LSTM_Jazz_Solo_phase1_history.png")
            model.set_weights(initial)
            # I left accuracy out because it measures the wrong thing for this model. Accuracy counts how often the model's single most likely next value is exactly the one in the training song. 
            # But many continuations are musically fine, and the app doesn't pick the most likely value. It samples from all of them with a temperature, which is what gives the solos variety. 
            # So accuracy stays low even when the model is good, and it keeps rising while the model memorises the training songs, which is when the music gets worse. 
            # The loss is a better guide. It measures how much probability the model gives the real next value, not just whether that value was its top guess. 
            # The held-out coarse score in phase 1 is better still for choosing epochs.
            model.compile(optimizer=Adam(learning_rate=LEARNING_RATE, weight_decay=0.01), loss="categorical_crossentropy") # no metrics=[...]
        else:
            print("Too little music to hold out validation measures: using a fixed number of epochs")
            epochs = epochs or DEFAULT_EPOCHS
    epochs = epochs or DEFAULT_EPOCHS
    X, Y = make_windows([s.values() for s in songs], vocab, m=m)
    print(f"Training on all measures for {epochs} epochs")
    history = model.fit(X, Y, epochs=epochs, batch_size=BATCH_SIZE, verbose=verbose,
                        callbacks=[CreateTensorBoardCallback("LSTM_Jazz_Solo"), TerminateOnNaN()]) # loss=categorical cross-entropy,
    print(f"Loss: {history.history['loss'][0]:.3f} -> {history.history['loss'][-1]:.3f}")
    PlotModelHistory("LSTM Jazz Solo", history)
    if not all(numpy.isfinite(w).all() for w in model.get_weights()):
        raise RuntimeError("training produced NaN/inf weights; nothing saved")
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_FILE)
    written = vocab.save(VOCABULARY_FILE)
    print(f"Saved {MODEL_FILE}; {VOCABULARY_FILE} {'saved' if written else 'unchanged (same training data)'}")
    return model, vocab


def load_trained():
    """
    The saved model and its vocabulary, checked to belong together.
    Vocabulary file (models/LSTM_Jazz_Solo_vocabulary.json):
    It's the model's dictionary: the list of every grammar value the model knows, in the order the model uses them. Without it, the model's numbers can't be turned back into music.
    What's in it: the 861 distinct grammar values found in the 19 training files, sorted, plus a fingerprint.
    Why the model needs it: the network itself only deals in numbers. Its input is a vector of 861 zeros with a single 1, and its output is 861 probabilities. 
    Nothing in LSTM_Jazz_Solo.keras records which value each of those 861 positions stands for. The vocabulary does: position i is values[i].

    - Going in (encoding): to feed the value C,0.250, the app looks up its position and sets that one input to 1.
    - Coming out (decoding): when the model gives its highest probability to output 412, the app looks up values[412] to learn which note or rest that was. That value is then turned into an actual note over the chords.

    Why it's a separate file: the list comes from the training data, so it can't be rebuilt reliably at generation time. Add, remove or edit one MIDI file and the set of values changes. Even one new value shifts the positions of every value sorted after it, so the old model's output 412 would now point at the wrong value, and generation would produce nonsense without any error. Saving the list at training time freezes the exact mapping the model learned. Generation also doesn't need to re-parse all 19 files to rebuild it.

    The fingerprint guards against mixing up files. It's a short hash of the 861 values, and it's stored in two places: in the vocabulary file, and as the model's name (LSTM_Jazz_Solo_fdb1dd41f8149420). When you run generate, load_trained() checks three things:

    - the model's name matches the vocabulary's fingerprint, i.e. both files come from the same training run;
    - the model has exactly as many outputs as the vocabulary has values;
    - the file's fingerprint still matches its values, i.e. nobody has edited the list by hand.

    If any check fails, you get an error telling you to retrain, instead of music generated with the wrong dictionary.    
    """
    if not MODEL_FILE.is_file() or not VOCABULARY_FILE.is_file():
        raise FileNotFoundError("no trained model: run `python -m Sequence.LSTM_Jazz_Solo train` first")
    model, vocab = load_model(MODEL_FILE), Vocabulary.load(VOCABULARY_FILE)
    if model.name != model_name(vocab) or model.output_shape[-1] != len(vocab):
        raise ValueError(f"{MODEL_FILE} and {VOCABULARY_FILE} come from different training runs: retrain")
    return model, vocab


# =====================================================================================================================
# 7. Improvising
# =====================================================================================================================
class Improviser:
    """Generates grammar values one step at a time with a trained model's LSTM and Dense layers."""
    def __init__(self, model: Model, vocab: Vocabulary):
        lstm = model.get_layer("lstm")
        self._dense = model.get_layer("next_value")
        self._cell = LSTM(lstm.units, return_state=True)
        self._cell.build((None, 1, len(vocab)))
        self._cell.set_weights(lstm.get_weights())
        self._vocab = vocab

    def measure(self, temperature: float = 0.75, max_beats: float | None = BEATS_PER_MEASURE) -> list[str]:
        """
        Values for one measure, starting from an empty memory and a zero input (as every training window starts).
        temperature 0: always the most likely value; > 0: sample from softmax(log p / temperature).
        max_beats: stop once the values' durations add up to this many beats (None: MAX_VALUES_PER_MEASURE values).
        """
        n = len(self._vocab)
        x = numpy.zeros((1, 1, n), dtype=numpy.float32)
        a = numpy.zeros((1, self._cell.units), dtype=numpy.float32)
        c = numpy.zeros_like(a)
        values, beats = [], 0.0
        for _ in range(MAX_VALUES_PER_MEASURE):
            _, a, c = self._cell(x, initial_state=[a, c])
            p = ops.convert_to_numpy(self._dense(a))[0].astype(numpy.float64) # a JAX array has no .numpy()
            if temperature and temperature > 0:
                logp = numpy.log(p + 1e-12) / temperature
                p = numpy.exp(logp - logp.max())
                i = int(rng.choice(n, p=p / p.sum()))
            else:
                i = int(numpy.argmax(p))
            values.append(self._vocab.values[i])
            beats += value_beats(values[-1])
            if max_beats and beats >= max_beats:
                break
            x = numpy.zeros((1, 1, n), dtype=numpy.float32)
            x[0, 0, i] = 1
        return values


def improvise(improviser: Improviser, chord_measures: OrderedDict, measures: int = None, temperature: float = None,
              clip: bool = None, sequential: bool = None, bpm: int = 130):
    """
    Improvise a melody over the chords, one measure at a time, and return a Stream of melody + chords.
    clip -- end each measure's melody at its bar line, so every note sounds over the chords it was chosen for.
            Without clipping all MAX_VALUES_PER_MEASURE values are generated (~7-8 beats), so each measure runs on over
            the next one or two (a dense, layered texture).
    """
    temperature = _G["temperature"] if temperature is None else temperature
    clip = _G["clip"] if clip is None else clip
    sequential = _G["sequential_notes"] if sequential is None else sequential
    keys = list(chord_measures)[:measures] if measures else list(chord_measures)
    out, offset = stream.Stream(), 0.0
    for m in tqdm(keys, desc="Improvising"):
        bar_chords = stream.Voice()
        for c in chord_measures[m]:
            bar_chords.insert(float(c.offset) % BEATS_PER_MEASURE, c)
        values = improviser.measure(temperature, BEATS_PER_MEASURE if clip else None)
        # Start every measure with a 16th-note chord tone, which gives the following values' ranges a reference note.
        grammar = ("C,0.25 " + " ".join(values)).replace(" A", " C").replace(" X", " C")
        notes = clean_up_notes(prune_notes(unparse_grammar(prune_grammar(grammar), bar_chords, sequential)))
        if clip:
            notes = [n for n in notes if n.offset < BEATS_PER_MEASURE]
            for n in notes:
                n.quarterLength = min(n.quarterLength, BEATS_PER_MEASURE - n.offset)
        for n in notes:
            out.insert(offset + n.offset, n)
        for c in bar_chords:
            out.insert(offset + c.offset, c)
        offset += BEATS_PER_MEASURE
    out.insert(0.0, tempo.MetronomeMark(number=bpm))
    return out


def save_midi(music, path=OUTPUT_MIDI):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mf = midi.translate.streamToMidiFile(music)
    mf.open(str(path), "wb")
    mf.write()
    mf.close()
    print(f"Saved {path}")


# =====================================================================================================================
# 8. Audio
# =====================================================================================================================
def render_wav(mid_path, wav_path=None):
    """
    MIDI -> WAV. Uses FluidSynth with a General MIDI soundfont when available (real instruments; install e.g.
    `sudo apt install fluidsynth fluid-soundfont-gm`, or set SOUNDFONT to any .sf2 file), otherwise a small additive
    synthesizer with correct timing.
    """
    wav_path = Path(wav_path or Path(mid_path).with_suffix(".wav"))
    fluidsynth = shutil.which("fluidsynth")
    soundfont = next((p for p in [os.environ.get("SOUNDFONT", ""), "/usr/share/sounds/sf2/FluidR3_GM.sf2",
                                  "/usr/share/soundfonts/FluidR3_GM.sf2", "/usr/share/sounds/sf2/default-GM.sf2"]
                      if p and Path(p).is_file()), None)
    if fluidsynth and soundfont:
        subprocess.run([fluidsynth, "-ni", "-F", str(wav_path), "-r", "44100", soundfont, str(mid_path)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"Saved {wav_path} (fluidsynth)")
        return wav_path
    notes, active, now = [], {}, 0.0
    for msg in MidiFile(str(mid_path)):            # msg.time is in seconds, tempo applied
        now += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            active.setdefault((msg.channel, msg.note), []).append((now, msg.velocity))
        elif msg.type in ("note_off", "note_on") and active.get((msg.channel, msg.note)):
            start, velocity = active[(msg.channel, msg.note)].pop(0)
            notes.append((start, max(now - start, 0.03), msg.note, velocity))
    rate = 44100
    out = numpy.zeros(int((max((s + d for s, d, _, _ in notes), default=0) + 1.0) * rate))
    for start, duration, pitch, velocity in notes:
        freq, release = 440.0 * 2 ** ((pitch - 69) / 12), 0.25
        t = numpy.arange(int((duration + release) * rate)) / rate
        tone = sum(a * numpy.sin(2 * numpy.pi * k * freq * t) for k, a in ((1, 1), (2, 0.45), (3, 0.2), (4, 0.08)))
        env = (numpy.exp(-t * (2.5 + freq / 400.0)) * numpy.minimum(1.0, t / 0.005)
               * numpy.where(t > duration, numpy.clip((duration + release - t) / release, 0, 1), 1.0))
        i = int(start * rate)
        out[i:i + len(t)] += ((velocity / 127.0) * tone * env)[:len(out) - i]
    out /= (numpy.max(numpy.abs(out)) + 1e-9) / 0.8
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((out * 32767).astype(numpy.int16).tobytes())
    print(f"Saved {wav_path} (built-in synthesizer; install fluidsynth + a GM soundfont for real instruments)")
    return wav_path


# =====================================================================================================================
# 9. Command line: only the choices made for one run; everything else is in the settings (see Settings)
# =====================================================================================================================
def load_songs() -> list[Song]:
    """Parse the training files; skip (with the reason) the ones that fail song_problems()."""
    sources = load_sources([TRAINING_MIDI], OVERRIDES_FILE)
    print(f"Reading {len(sources)} MIDI files from {TRAINING_MIDI}")
    unique, seen = [], {}
    for src in sources:              # the same file under two names would count its music twice
        digest = hashlib.sha256(src.path.read_bytes()).hexdigest()
        if digest in seen:
            print(f"  skip {src.name}: same content as {seen[digest]}")
        else:
            seen[digest] = src.name
            unique.append(src)
    songs = []
    for song in filter(None, (load_song(src) for src in unique)):
        problems = song_problems(song)
        if problems:
            print(f"  skip {song.name}: " + "; ".join(problems))
        else:
            songs.append(song)
    return songs


def _simplify(text: str) -> str:
    """Lower case letters and digits only: "A Night in Tunisia" and "A_Night_in_Tunisia" compare equal."""
    return "".join(ch for ch in text.lower() if ch.isalnum())


def find_song(name: str) -> Path:
    """The training file whose name contains `name`, ignoring case, spaces and punctuation (an exact name wins)."""
    files = find_midi_files([TRAINING_MIDI])
    key = _simplify(Path(name).stem if name.lower().endswith((".mid", ".midi")) else name)
    exact = [f for f in files if _simplify(f.stem) == key]
    matches = exact or [f for f in files if key in _simplify(f.stem)]
    if len(matches) == 1:
        return matches[0]
    available = ", ".join(f.stem for f in (matches or files))
    raise ValueError(f"'{name}' matches {'several' if matches else 'no'} songs in {TRAINING_MIDI}: {available}")


def song_tempo(score, default=130) -> int:
    marks = [m.number for m in score.flatten().getElementsByClass(tempo.MetronomeMark) if m.number]
    return round(marks[0]) if marks else default


def cmd_parts(args):
    files = [find_song(args.song)] if args.song else [TRAINING_MIDI]
    for src in load_sources(files, OVERRIDES_FILE):
        score = converter.parse(str(src.path))
        print(f"\n{src.name}" + ("" if is_four_four(score) else "   (not 4/4: skipped in training)"))
        for p in summarize_parts(score):
            print(f"  {p.index:2d} {p.name[:20]:20s} notes {p.notes:5d}  chords {p.chords:4d}  single {p.single:4.0%}  "
                  f"median pitch {p.median:5.1f}{'  drums' if p.drum else ''}")
        try:
            print(f"  -> {resolve_roles(src, score)}")
        except ValueError as e:
            print(f"  -> {e}")


def cmd_train(args):
    songs = load_songs()
    if not songs:
        raise ValueError(f"no usable training files in {TRAINING_MIDI}")
    train(songs, None if _T["early_stopping"] else DEFAULT_EPOCHS, _T["early_stopping"], verbose=1 if _T["verbose"] else 0)


def cmd_generate(args):
    """
    Improvise over the chords of a training song (its parts and sections corrected by overrides.json, if the file exists and has an entry for the song), from --start for -m measures.
    overrides.json holds corrections to what the app works out automatically for a MIDI file. It's optional: generation and training both work without it, and today it has an entry for only one file, original_metheny.mid.

    What the app does automatically. For each MIDI file, the app has to decide two things:
    1. Which part is which. A MIDI file has several instrument parts, and the app needs to know which one is the melody (what it learns to improvise), which gives the chords (the harmony it improvises over), the bass, and which parts make up the harmony. detect_parts guesses this from each part's notes: how many notes it has, how often several sound together, how high it plays, and whether it's drums.
    2. Which measures to use. By default, the whole piece.

    What the file can change, per MIDI file:
    - melody, chords, bass, harmony: part numbers that replace a wrong guess. They're the numbers python -m Sequence.LSTM_Jazz_Solo parts lists. Any role you leave out is still detected automatically.
    - sections: the stretches of the song to use instead of the whole piece, as [start, end] in quarter notes (4 per measure).

    The Metheny entry uses both. The guitar (part 5) is set as the melody, and only the guitar solo (measures 65 to 136) and the two theme statements (11–18 and 27–34) are used. As its _why note says, elsewhere the guitar strums chords or repeats a 3-note riff, which would teach the model the wrong thing.

    Its role in generation. generate improvises a new melody over the chords of a training song, and overrides.json decides which chords those are:
    - The chord part: if the file names one, it's used; otherwise the detected one.
    - The measures: with sections, the app only collects chords from those stretches, so generating over the Metheny file follows the chords of the solo and the themes, not the whole song. Without sections, it uses every measure that has chords. --start and -m then pick where to begin and how many measures to play.

    Without the file: load_sources reads it only if it exists. If it's missing, or has no entry for the song, every file falls back to the automatic detection and the whole piece. So with your default song, A Night in Tunisia, which has no entry, generation already runs exactly as if the file didn't exist.

    Things change only for a file where automatic detection gets it wrong. Without its entry:
    - if no part looks like a melody, the file is skipped in training ("set its parts in overrides.json"), and generation over it stops with that error;
    - if the guess is wrong but plausible, the app quietly uses the wrong part or the whole piece. For Metheny, that means training on the strummed chords and riffs too, and generating over every measure, not just the solo and themes.    
    """
    model, vocab = load_trained()
    source = load_sources([find_song(args.song or _G["song"])], OVERRIDES_FILE)[0]
    score = converter.parse(str(source.path))
    _, chords = parse_measures(score, resolve_roles(source, score), source.sections)
    if args.start:
        chords = OrderedDict((m, c) for m, c in chords.items() if m >= args.start - 1)   # measures counted from 1
        if not chords:
            raise ValueError(f"{source.name} has no chords from measure {args.start}")
    bpm = song_tempo(score) if _G["bpm"] == "auto" else _G["bpm"]
    first = next(iter(chords)) + 1
    print(f"Improvising over {source.path.stem} from measure {first}, {min(args.measures or len(chords), len(chords))} measures, {bpm} bpm")
    music = improvise(Improviser(model, vocab), chords, args.measures, args.temperature, bpm=bpm)
    save_midi(music, OUTPUT_MIDI)
    render_wav(OUTPUT_MIDI)


def cmd_settings(args):
    """Every setting, by section: its environment variable, the value in effect and where that value came from."""
    print(f"Settings file: {Path(os.environ.get(ENV_PREFIX + 'SETTINGS', SETTINGS_FILE))} "
          f"(another file: {ENV_PREFIX}SETTINGS)")
    print("Override any setting with its environment variable, or a line in .env: VARIABLE=value\n")
    def toml(value):                               # as written in settings.toml: true, "text", 0.5
        return str(value).lower() if isinstance(value, bool) else json.dumps(value) if isinstance(value, str) else str(value)
    width = max(len(env_name(section, k)) for section, values in SETTINGS.items() for k in values)
    for section, values in SETTINGS.items():
        if not values:
            continue
        print(f"[{section}]")
        for key, value in values.items():
            source = SETTINGS_SOURCES.get((section, key), "file")
            source = "" if source == "file" else f"   <- {source}"   # mark only the overridden ones
            print(f"  {env_name(section, key):<{width}}  {key} = {toml(value)}{source}")
        print()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Learn jazz improvisation from MIDI files with an LSTM and improvise new solos. "
                    "Settings: data/LSTM_Jazz_Solo/settings.toml, overridable with LSTM_JAZZ_SOLO_* environment variables or .env.")
    parser.add_argument("command", nargs="?", choices=["run", "train", "generate", "parts", "settings"], default="run",
                        help="run (default): train if there is no saved model, then generate; "
                             "train: train a new model; generate: improvise with the saved model; parts: show detected parts; "
                             "settings: list every setting with its environment variable, value and source")
    parser.add_argument("song", nargs="?", help="training song to improvise over (or to show parts of), by any part of its "
                        f"file name, e.g. metheny or tunisia (default: {_G['song']})")
    parser.add_argument("-m", "--measures", type=int, help="number of measures to improvise (default: to the end of the song)")
    parser.add_argument("--start", type=int, help="measure of the song to start from, counted from 1 (default: its first)")
    parser.add_argument("-t", "--temperature", type=float,
                        help=f"0: always the most likely next value; higher: more adventurous (default {_G['temperature']})")
    args = parser.parse_args(argv)
    if args.command == "settings":                 # needs no GPU, model or MIDI files
        cmd_settings(args)
        return
    # Must run BEFORE anything touches the GPU. Once TensorFlow has initialized the GPU, set_memory_growth() can no longer be changed ("Physical devices cannot be modified after being initialized").
    # Without memory growth, TensorFlow tries to reserve most of the GPU memory up front, and fails with CUDA_ERROR_OUT_OF_MEMORY when another process
    # (another training run, Jupyter, the desktop) is already using some of it. With it, TensorFlow allocates only what the model needs, as it needs it.
    InitializeGPU()
    try:
        if args.command == "parts":
            cmd_parts(args)
        elif args.command == "train":
            cmd_train(args)
        elif args.command == "generate":
            cmd_generate(args)
        else:
            if not (MODEL_FILE.is_file() and VOCABULARY_FILE.is_file()):
                cmd_train(args)
            cmd_generate(args)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"Error: {e}")


if __name__ == "__main__":
    main()
