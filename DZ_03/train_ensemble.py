"""Train a CNN and select LR/CNN soft-voting weights on validation only."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import random
import time

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, auc, roc_auc_score

from app.classifier import preprocess
from app.ensemble import StyleEnsemble
from .model_pre import OUT_DIR, ROOT
from .train_classifier import evaluate, load_splits, split_fingerprints


def probability_metrics(labels, probabilities):
    metrics = evaluate(labels, probabilities.argmax(axis=1))
    precision, recall, _ = precision_recall_curve(labels, probabilities[:, 1])
    metrics.update(weighted_f1=metrics["classification_report"]["weighted avg"]["f1-score"],
                   roc_auc=roc_auc_score(labels, probabilities[:, 1]),
                   average_precision=average_precision_score(labels, probabilities[:, 1]),
                   pr_auc=auc(recall, precision))
    return metrics


def select_weight(labels, logistic, cnn):
    """Descending weights resolve exact metric ties in favor of more LR."""
    grid = []
    for weight in np.linspace(1, 0, 21):
        prediction = (weight * logistic + (1 - weight) * cnn).argmax(axis=1)
        scores = evaluate(labels, prediction)
        grid.append({"lr_weight": round(float(weight), 2), "macro_f1": scores["macro_f1"],
                     "accuracy": scores["accuracy"]})
    winner = max(grid, key=lambda row: row["macro_f1"])
    return winner["lr_weight"], grid


def error_summary(frame, prediction):
    """Aggregate errors without publishing corpus texts or source identifiers."""
    rows = frame.assign(prediction=prediction, wrong=np.asarray(frame.label) != prediction,
                        length=frame.text.map(lambda text: len(preprocess(text).split())))
    summary = {"errors": int(rows.wrong.sum()), "by_domain": {}, "by_length": {}}
    if "domain" in rows:
        for domain, group in rows.groupby("domain"):
            summary["by_domain"][str(domain)] = {"rows": len(group), "errors": int(group.wrong.sum())}
    for low, high in [(0, 10), (11, 30), (31, 100), (101, 300)]:
        group = rows[rows.length.between(low, high)]
        summary["by_length"][f"{low}-{high}"] = {"rows": len(group), "errors": int(group.wrong.sum())}
    return summary


def train(data_dir, baseline_path, out_dir, epochs=8, batch_size=256, seed=42, device="auto"):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from app.text_cnn import TextCNN, encode_texts, predict_probabilities

    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs и batch_size должны быть положительными")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    splits = load_splits(data_dir)
    fingerprints = split_fingerprints(splits)
    baseline = joblib.load(baseline_path)
    if baseline.get("version") != 1 or baseline["metadata"]["split_fingerprints"] != fingerprints:
        raise ValueError("Базовая модель несовместима с текущими выборками; обучите её заново")
    if baseline["metadata"].get("experiment") != "real_only":
        raise ValueError("Для сравнения нужна базовая модель real_only")
    logistic = baseline["pipeline"]
    if list(logistic.classes_) != [0, 1] or isinstance(logistic, StyleEnsemble):
        raise ValueError("Нужна исходная LogisticRegression с классами [0, 1]")
    counter = Counter(token for text in splits["train"].text for token in preprocess(text).split())
    vocabulary = {token: index + 2 for index, (token, _) in enumerate(
        sorted(((token, count) for token, count in counter.items() if count >= 2),
               key=lambda item: (-item[1], item[0]))[:30000])}
    max_length = 128
    encoded = {name: encode_texts(frame.text.tolist(), vocabulary, max_length) for name, frame in splits.items()}
    config = {"vocab_size": len(vocabulary) + 2, "embedding_dim": 96, "filters": 64,
              "kernels": (2, 3, 4), "dropout": 0.3}
    model = TextCNN(**config).to(device)
    labels = splits["train"].label.to_numpy(copy=True)
    counts = np.bincount(labels, minlength=2)
    weights = torch.tensor(len(labels) / (2 * counts), dtype=torch.float32, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    loader = DataLoader(TensorDataset(torch.from_numpy(encoded["train"]), torch.from_numpy(labels)),
                        batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    best_score, best_state, best_epoch = -1.0, None, None
    history = []
    started = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        for tokens, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(tokens.to(device)), targets.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        probability = predict_probabilities(model, encoded["val"], device, batch_size)
        scores = probability_metrics(splits["val"].label, probability)
        history.append({"epoch": epoch, "validation_macro_f1": scores["macro_f1"],
                        "validation_accuracy": scores["accuracy"]})
        if scores["macro_f1"] > best_score:
            best_score, best_epoch = scores["macro_f1"], epoch
            best_state = {key: value.detach().cpu().numpy().copy() for key, value in model.state_dict().items()}
        print(f"Epoch {epoch}/{epochs}: val macro-F1={scores['macro_f1']:.4f}, acc={scores['accuracy']:.4f}", flush=True)
    model.load_state_dict({key: torch.from_numpy(value).to(device) for key, value in best_state.items()})
    # Match the application's CPU inference for weight selection and final metrics.
    # CUDA convolutions may differ slightly from CPU near the decision threshold.
    model.to("cpu")
    # No test predictions or metrics are used in checkpoint/weight selection.
    lr_val = logistic.predict_proba(splits["val"].text)
    cnn_val = predict_probabilities(model, encoded["val"], "cpu", batch_size)
    weight, grid = select_weight(splits["val"].label, lr_val, cnn_val)
    ensemble = StyleEnsemble(logistic, vocabulary, config, best_state, weight, max_length)
    metrics, errors = {}, {}
    for name in ("val", "test"):
        frame = splits[name]
        lr_prob = lr_val if name == "val" else logistic.predict_proba(frame.text)
        cnn_prob = cnn_val if name == "val" else predict_probabilities(model, encoded[name], "cpu", batch_size)
        probabilities = {"logistic": lr_prob, "cnn": cnn_prob,
                         "ensemble": weight * lr_prob + (1 - weight) * cnn_prob}
        metrics[name] = {method: probability_metrics(frame.label, prob) for method, prob in probabilities.items()}
        if name == "test":
            errors = {method: error_summary(frame, prob.argmax(axis=1)) for method, prob in probabilities.items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "style_ensemble.joblib"
    metadata = {"model_type": "tfidf-lr-cnn-ensemble", "experiment": "real_only_ensemble",
                "split_fingerprints": fingerprints, "selection_metric": "validation_macro_f1",
                "lr_weight": weight, "cnn_weight": round(1 - weight, 2), "seed": seed,
                "best_epoch": best_epoch, "max_length": max_length,
                "torch_version": str(torch.__version__), "device": device, "inference_device": "cpu",
                "baseline_sha256": hashlib.sha256(baseline_path.read_bytes()).hexdigest()}
    joblib.dump({"version": 1, "pipeline": ensemble, "metadata": metadata}, path)
    # Verify exported inference agrees with training before publishing metrics.
    restored = joblib.load(path)["pipeline"]
    exported_prob = restored.predict_proba(splits["val"].text)
    np.testing.assert_allclose(exported_prob, weight * lr_val + (1 - weight) * cnn_val, atol=1e-5, rtol=1e-5)
    if not np.array_equal(exported_prob.argmax(axis=1),
                          (weight * lr_val + (1 - weight) * cnn_val).argmax(axis=1)):
        raise ValueError("CPU-предсказания экспортированной модели отличаются от обученной")
    result = {"schema_version": 1, "recorded_on": date.today().isoformat(),
              "metadata": metadata, "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "training_seconds": round(time.monotonic() - started, 2), "epochs": epochs,
              "batch_size": batch_size, "history": history, "weight_grid": grid,
              "metrics": metrics, "test_error_analysis": errors,
              "limitations": ["Weak domain labels; audio quality and transcript WER are not measured.",
                              "Validation is used for checkpoint and weight selection; test is for final evaluation.",
                              "Scores do not establish generalization to Telegram voice messages."]}
    (out_dir / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# LogisticRegression, CNN и ансамбль", "",
             "Вес подобран только на validation по macro-F1; при равенстве предпочтителен больший вес LR.",
             f"LR: {weight:.2f}; CNN: {1-weight:.2f}; лучшая эпоха CNN: {best_epoch}.", "",
             "| Выборка | Метод | Accuracy | Macro-F1 | Weighted-F1 | ROC-AUC | PR-AUC |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for name, methods in metrics.items():
        for method, scores in methods.items():
            lines.append(f"| {name} | {method} | " + " | ".join(
                f"{scores[key]:.4f}" for key in ("accuracy", "macro_f1", "weighted_f1", "roc_auc", "pr_auc")) + " |")
    lines += ["", "PR-AUC: трапецеидальная площадь, положительный класс — 1. Average precision отдельно в JSON.",
              "Confusion matrix, сетка весов, история обучения и агрегаты ошибок находятся в comparison.json.",
              "Исходная модель приложения не заменена; улучшение на test не гарантируется."]
    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=OUT_DIR)
    parser.add_argument("--baseline", type=Path, default=ROOT / "models/style_classifier.joblib")
    parser.add_argument("--out", type=Path, default=ROOT / "models/ensemble")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    train(args.data, args.baseline, args.out, args.epochs, args.batch_size, args.seed, args.device)


if __name__ == "__main__":
    main()
