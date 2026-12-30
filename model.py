"""LSTM language model for symbolic MIDI note events."""
import torch
from torch import nn


class MelodyLSTM(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int = 96,
                 hidden_dim: int = 192, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, num_layers=layers,
            batch_first=True, dropout=dropout if layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def forward(self, tokens):
        embedded = self.embedding(tokens)
        sequence, _ = self.lstm(embedded)
        return self.output(self.dropout(sequence))
