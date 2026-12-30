"""Train MelodyForge's LSTM on a collection of MIDI files."""
import argparse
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


def train_model(data_dir="data/midi", epochs=30, window=32, batch_size=64,
                learning_rate=0.001, checkpoint_path="artifacts/melody_lstm.pt",
                vocab_path="artifacts/vocab.json", progress_callback=None):
    """Train from MIDI files and save a checkpoint plus its vocabulary."""
    if epochs < 1 or window < 2 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("Training settings must be positive (window must be at least 2).")

    sequences = collect_sequences(data_dir)
    if not sequences:
        raise ValueError("No usable MIDI files found. Upload MIDI files containing at least 12 note events.")

    tokens = sorted({event for sequence in sequences for event in sequence})
    vocab = {token: index for index, token in enumerate(tokens)}
    encoded = [[vocab[token] for token in sequence] for sequence in sequences]
    dataset = WindowDataset(encoded, window)
    if not len(dataset):
        raise ValueError("The MIDI collection is too small for the selected sequence window. Add longer MIDI files or reduce the window size.")

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MelodyLSTM(len(vocab)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    history = []

    for epoch in range(epochs):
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
        average_loss = total / len(loader)
        history.append(average_loss)
        if progress_callback:
            progress_callback(epoch + 1, epochs, average_loss)

    checkpoint = Path(checkpoint_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.cpu().state_dict(), "vocab_size": len(vocab)}, checkpoint)
    save_vocab(vocab, vocab_path)

    return {
        "files": len(sequences),
        "windows": len(dataset),
        "vocabulary": len(vocab),
        "final_loss": history[-1],
        "loss_history": history,
        "checkpoint": str(checkpoint),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/midi")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()

    try:
        result = train_model(
            data_dir=args.data_dir,
            epochs=args.epochs,
            window=args.window,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            progress_callback=lambda epoch, total, loss: print(
                f"Epoch {epoch:03d}/{total} | loss {loss:.4f}"
            ),
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    print(
        f"Training complete. {result['files']} MIDI files, "
        f"{result['windows']} windows, {result['vocabulary']} events."
    )


if __name__ == "__main__":
    main()
