"""Train MelodyForge's LSTM on a collection of MIDI files."""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from music_data import collect_sequences, save_vocab
from model import MelodyLSTM


class WindowDataset(Dataset):
    def __init__(self, sequences, window=32):
        self.samples = []
        for sequence in sequences:
            for start in range(max(0, len(sequence) - window)):
                chunk = sequence[start:start + window + 1]
                if len(chunk) == window + 1:
                    self.samples.append(chunk)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        chunk = self.samples[index]
        return torch.tensor(chunk[:-1]), torch.tensor(chunk[1:])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/midi")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()

    sequences = collect_sequences(args.data_dir)
    if not sequences:
        raise SystemExit("No usable MIDI files found. Add .mid or .midi files to data/midi.")

    tokens = sorted({event for sequence in sequences for event in sequence})
    vocab = {token: index for index, token in enumerate(tokens)}
    encoded = [[vocab[token] for token in sequence] for sequence in sequences]
    dataset = WindowDataset(encoded, args.window)
    if not len(dataset):
        raise SystemExit("The MIDI collection is too small to create training windows.")

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MelodyLSTM(len(vocab)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(inputs)
            loss = loss_fn(logits.reshape(-1, len(vocab)), targets.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        print(f"Epoch {epoch + 1:03d}/{args.epochs} | loss {total / len(loader):.4f}")

    Path("artifacts").mkdir(exist_ok=True)
    torch.save({"state_dict": model.cpu().state_dict(), "vocab_size": len(vocab)}, "artifacts/melody_lstm.pt")
    save_vocab(vocab, "artifacts/vocab.json")
    print(f"Training complete. {len(sequences)} MIDI files, {len(dataset)} windows, {len(vocab)} events.")


if __name__ == "__main__":
    main()
