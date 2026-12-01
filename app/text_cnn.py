"""Word CNN shared by offline training and optional ensemble inference."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .classifier import preprocess


def encode_texts(texts, vocabulary, max_length):
    result = np.zeros((len(texts), max_length), dtype=np.int64)
    for row, text in enumerate(texts):
        tokens = preprocess(text).split()[:max_length]
        result[row, :len(tokens)] = [vocabulary.get(token, 1) for token in tokens]
    return result


class TextCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim=96, filters=64, kernels=(2, 3, 4), dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convolutions = nn.ModuleList(nn.Conv1d(embedding_dim, filters, kernel) for kernel in kernels)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(filters * len(kernels), 2)

    def forward(self, tokens):
        lengths = tokens.ne(0).sum(dim=1)
        embedded = self.embedding(tokens).transpose(1, 2)
        features = []
        for convolution in self.convolutions:
            activations = convolution(embedded).relu()
            valid_count = (lengths - convolution.kernel_size[0] + 1).clamp(min=0)
            valid = torch.arange(activations.shape[2], device=tokens.device)[None, :] < valid_count[:, None]
            pooled = activations.masked_fill(~valid[:, None, :], -torch.inf).amax(dim=2)
            features.append(torch.where(valid_count[:, None] > 0, pooled, 0.0))
        return self.head(self.dropout(torch.cat(features, dim=1)))


def predict_probabilities(model, encoded, device="cpu", batch_size=256):
    model.eval()
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(encoded), batch_size):
            tokens = torch.as_tensor(encoded[start:start + batch_size], device=device)
            probabilities.append(model(tokens).softmax(dim=1).cpu().numpy())
    return np.concatenate(probabilities) if probabilities else np.empty((0, 2))
