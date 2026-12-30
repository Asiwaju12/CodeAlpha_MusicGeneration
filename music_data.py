"""MIDI parsing, note-sequence preprocessing, and MIDI export helpers."""
import json
from pathlib import Path

from music21 import chord, converter, note, stream, tempo

DURATIONS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)


def quantize_duration(value):
    """Map a MIDI duration to the nearest duration supported by the model."""
    return min(DURATIONS, key=lambda item: abs(item - max(0.25, float(value))))


def midi_to_events(path):
    """Convert a MIDI file into ordered pitch/duration tokens.

    Chords are represented as simultaneous pitches in a stable ascending order.
    This keeps the vocabulary symbolic and lets the LSTM learn note transitions.
    """
    score = converter.parse(str(path))
    events = []
    for element in score.flatten().notes:
        if isinstance(element, note.Note):
            pitches = [element.pitch.nameWithOctave]
        elif isinstance(element, chord.Chord):
            pitches = [pitch.nameWithOctave for pitch in sorted(element.pitches)]
        elif isinstance(element, note.Rest):
            pitches = ["REST"]
        else:
            continue

        duration = quantize_duration(element.quarterLength)
        for pitch in pitches:
            events.append((float(element.offset), f"{pitch}|{duration}"))

    events.sort(key=lambda item: item[0])
    return [event for _, event in events]


def collect_sequences(directory):
    """Read usable MIDI files recursively, skipping malformed files."""
    root = Path(directory)
    if not root.exists():
        return []

    sequences = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".mid", ".midi"}:
            continue
        try:
            events = midi_to_events(path)
            if len(events) >= 12:
                sequences.append(events)
        except Exception as exc:
            print(f"Skipping {path.name}: {exc}")
    return sequences


def save_vocab(vocab, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(vocab, indent=2), encoding="utf-8")


def load_vocab(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def events_to_midi(events, output_path, bpm=110):
    """Write pitch/duration tokens to a standard MIDI file."""
    if not 30 <= int(bpm) <= 300:
        raise ValueError("Tempo must be between 30 and 300 BPM.")

    result = stream.Stream()
    result.append(tempo.MetronomeMark(number=int(bpm)))
    cursor = 0.0
    for event in events:
        name, duration_text = event.rsplit("|", 1)
        duration = float(duration_text)
        if duration <= 0:
            raise ValueError(f"Invalid note duration: {duration_text}")
        item = note.Rest(quarterLength=duration) if name == "REST" else note.Note(
            name, quarterLength=duration
        )
        item.offset = cursor
        result.append(item)
        cursor += duration

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.write("midi", fp=str(output_path))
    return str(output_path)
