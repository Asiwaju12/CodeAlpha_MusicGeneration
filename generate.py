"""Generate a new melody from a trained MelodyForge checkpoint."""
import argparse
import random

import torch

from model import MelodyLSTM
from music_data import events_to_midi, load_vocab


def encode_seed(seed, vocab):
    """Accept either full tokens (C4|1.0) or simple note names (C4)."""
    if not seed:
        return []

    encoded = []
    for raw_item in seed.split(","):
        item = raw_item.strip()
        if not item:
            continue
        if item in vocab:
            encoded.append(vocab[item])
            continue

        candidates = [
            token for token in vocab
            if token.split("|", 1)[0] == item
        ]
        if candidates:
            preferred = next((token for token in candidates if token.endswith("|1.0")), candidates[0])
            encoded.append(vocab[preferred])
    return encoded


def sample_next(logits, temperature=0.9):
    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")
    probabilities = torch.softmax(logits / temperature, dim=-1)
    return int(torch.multinomial(probabilities, 1).item())


def generate(checkpoint, vocab_path, seed=None, length=96, temperature=0.9):
    if length < 1:
        raise ValueError("Generation length must be at least one event.")
    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")

    vocab = load_vocab(vocab_path)
    if not vocab:
        raise ValueError("The vocabulary is empty. Train the model again with MIDI data.")

    inverse = {index: token for token, index in vocab.items()}
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = MelodyLSTM(saved["vocab_size"])
    model.load_state_dict(saved["state_dict"])
    model.eval()

    encoded = encode_seed(seed, vocab)
    if not encoded:
        encoded = [random.randrange(len(vocab))]

    generated = list(encoded)
    with torch.no_grad():
        for _ in range(length):
            context = torch.tensor([generated[-32:]], dtype=torch.long)
            logits = model(context)[0, -1]
            generated.append(sample_next(logits, temperature))
    return [inverse[index] for index in generated]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="artifacts/melody_lstm.pt")
    parser.add_argument("--vocab", default="artifacts/vocab.json")
    parser.add_argument("--output", default="generated/melody.mid")
    parser.add_argument("--seed", default="")
    parser.add_argument("--length", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--bpm", type=int, default=110)
    args = parser.parse_args()
    events = generate(args.checkpoint, args.vocab, args.seed, args.length, args.temperature)
    events_to_midi(events, args.output, args.bpm)
    print(f"Saved {len(events)} events to {args.output}")


if __name__ == "__main__":
    main()
