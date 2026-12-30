"""Generate a new melody from a trained MelodyForge checkpoint."""
import argparse
import random
import torch
from model import MelodyLSTM
from music_data import load_vocab, events_to_midi


def sample_next(logits, temperature=0.9):
    logits = logits / max(0.05, temperature)
    probabilities = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probabilities, 1).item())


def generate(checkpoint, vocab_path, seed=None, length=96, temperature=0.9):
    vocab = load_vocab(vocab_path)
    inverse = {index: token for token, index in vocab.items()}
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = MelodyLSTM(saved["vocab_size"])
    model.load_state_dict(saved["state_dict"])
    model.eval()

    if seed:
        initial = [item.strip() for item in seed.split(",") if item.strip()]
        encoded = [vocab[item] for item in initial if item in vocab]
    else:
        encoded = []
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
