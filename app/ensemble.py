"""Serializable LR + CNN soft voting; PyTorch is loaded only for CNN inference."""
from __future__ import annotations

import numpy as np


class StyleEnsemble:
    classes_ = np.array([0, 1])

    def __init__(self, logistic, vocabulary, cnn_config, cnn_state, lr_weight, max_length=128):
        self.logistic = logistic
        self.vocabulary = vocabulary
        self.cnn_config = cnn_config
        self.cnn_state = cnn_state
        self.lr_weight = float(lr_weight)
        self.max_length = max_length
        self._network = None

    def __getstate__(self):
        return {**self.__dict__, "_network": None}

    def predict_proba(self, texts):
        texts = list(texts)
        logistic = self.logistic.predict_proba(texts)
        if self.lr_weight == 1.0:
            return logistic
        try:
            import torch
            from .text_cnn import TextCNN, encode_texts, predict_probabilities
        except ImportError as exc:
            raise RuntimeError("Для ансамбля установите зависимости: uv sync --locked --extra ensemble") from exc
        if self._network is None:
            network = TextCNN(**self.cnn_config)
            network.load_state_dict({key: torch.from_numpy(value.copy()) for key, value in self.cnn_state.items()})
            network.eval()
            self._network = network
        encoded = encode_texts(texts, self.vocabulary, self.max_length)
        cnn = predict_probabilities(self._network, encoded)
        return self.lr_weight * logistic + (1 - self.lr_weight) * cnn

    def predict(self, texts):
        return self.predict_proba(texts).argmax(axis=1)
