"""MIDI parsing, vocabulary creation, and MIDI export helpers."""
import json
from pathlib import Path
from music21 import converter, instrument, note, stream, tempo

DURATIONS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)


def quantize_duration(value):
    return min(DURATIONS, key=lambda item: abs(item - max(0.25, float(value))))


def midi_to_events(path):
    score = converter.parse(str(path))
    part = score.flatten()
    events = []
    for element in part.notes:
        if isinstance(element, note.Note):
            pitch = element.pitch.nameWithOctave
            duration = quantize_duration(element.quarterLength)
            events.append((element.offset, f"{pitch}|{duration}"))
        elif isinstance(element, note.Rest):
            duration = quantize_duration(element.quarterLength)
            events.append((element.offset, f"REST|{duration}"))
    events.sort(key=lambda item: item[0])
    return [event for _, event in events]


def collect_sequences(directory):
    sequences = []
    for path in sorted(Path(directory).rglob("*")):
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
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(vocab, indent=2), encoding="utf-8")


def load_vocab(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def events_to_midi(events, output_path, bpm=110):
    result = stream.Stream()
    result.append(tempo.MetronomeMark(number=int(bpm)))
    cursor = 0.0
    for event in events:
        name, duration_text = event.rsplit("|", 1)
        duration = float(duration_text)
        if name == "REST":
            item = note.Rest(quarterLength=duration)
        else:
            item = note.Note(name, quarterLength=duration)
        item.offset = cursor
        result.append(item)
        cursor += duration
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    result.write("midi", fp=str(output_path))
    return str(output_path)
