import tempfile
import unittest
from pathlib import Path

import torch
from music21 import note, stream

from model import MelodyLSTM
from music_data import collect_sequences, events_to_midi, midi_to_events, quantize_duration


class MelodyForgeTests(unittest.TestCase):
    def test_duration_quantization(self):
        self.assertEqual(quantize_duration(0.49), 0.5)
        self.assertEqual(quantize_duration(1.1), 1.0)
        self.assertEqual(quantize_duration(0), 0.25)

    def test_lstm_output_shape(self):
        model = MelodyLSTM(vocab_size=17)
        tokens = torch.randint(0, 17, (3, 12))
        self.assertEqual(tuple(model(tokens).shape), (3, 12, 17))

    def test_midi_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.mid"
            target = Path(directory) / "roundtrip.mid"
            score = stream.Stream()
            score.append(note.Note("C4", quarterLength=1))
            score.append(note.Note("E4", quarterLength=0.5))
            score.append(note.Note("G4", quarterLength=1.5))
            score.write("midi", fp=str(source))

            events = midi_to_events(source)
            self.assertEqual(events, ["C4|1.0", "E4|0.5", "G4|1.5"])
            events_to_midi(events, target, bpm=100)
            self.assertTrue(target.exists())
            self.assertGreater(target.stat().st_size, 0)

    def test_collect_sequences_ignores_short_files(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "short.mid"
            score = stream.Stream()
            score.append(note.Note("C4", quarterLength=1))
            score.write("midi", fp=str(source))
            self.assertEqual(collect_sequences(directory), [])


if __name__ == "__main__":
    unittest.main()
