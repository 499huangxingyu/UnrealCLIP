#!/usr/bin/env python3
"""Evaluate zero-shot stenosis/plaque detection from a labeled sample CSV."""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoTokenizer

from unrealclip import UnrealCLIP
from unrealclip.data import load_volume, to_multichannel, window_ct
from unrealclip.models.pu_supervision import VESSEL_FULL_NAMES, VESSEL_NAMES


TASKS = ("stenosis", "plaque")


def binary_auc(labels, probabilities):
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    ordered = sorted(zip(probabilities, labels))
    rank_sum = 0.0
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        average_rank = (index + 1 + end) / 2.0
        rank_sum += average_rank * sum(label for _, label in ordered[index:end])
        index = end
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def metric_row(rows, vessel, task):
    selected = [row for row in rows if row["vessel"] == vessel and row["task"] == task]
    labels = [int(row["true_label"]) for row in selected]
    probabilities = [float(row["predicted_probability"]) for row in selected]
    predictions = [int(probability >= 0.5) for probability in probabilities]
    tp = sum(prediction == 1 and label == 1 for prediction, label in zip(predictions, labels))
    fp = sum(prediction == 1 and label == 0 for prediction, label in zip(predictions, labels))
    fn = sum(prediction == 0 and label == 1 for prediction, label in zip(predictions, labels))
    denominator = 2 * tp + fp + fn
    auc = binary_auc(labels, probabilities)
    return {
        "vessel": vessel,
        "task": task,
        "n": len(labels),
        "positives": sum(labels),
        "auc": "" if auc is None else f"{auc:.6f}",
        "accuracy": f"{sum(p == y for p, y in zip(predictions, labels)) / len(labels):.6f}",
        "f1": "" if denominator == 0 else f"{2 * tp / denominator:.6f}",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--labels", required=True, help="CSV with case_id, image_file and 8 labels")
    parser.add_argument("--text-model", default="bert-base-uncased")
    parser.add_argument("--image-dir", help="Defaults to images/ next to the labels CSV")
    parser.add_argument("--output", help="Defaults to predictions.csv next to the labels CSV")
    parser.add_argument("--metrics", help="Defaults to metrics.csv next to the labels CSV")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    sample_dir = os.path.dirname(os.path.abspath(args.labels))
    image_dir = args.image_dir or os.path.join(sample_dir, "images")
    output_path = args.output or os.path.join(sample_dir, "predictions.csv")
    metrics_path = args.metrics or os.path.join(sample_dir, "metrics.csv")
    with open(args.labels, "r", encoding="utf-8-sig", newline="") as handle:
        samples = list(csv.DictReader(handle))
    if not samples:
        raise ValueError("The sample CSV is empty")

    model = UnrealCLIP.from_checkpoint(
        args.checkpoint, text_model=args.text_model, device=args.device
    )
    tokenizer = AutoTokenizer.from_pretrained(args.text_model)
    statements = [
        statement
        for task in TASKS
        for name in VESSEL_FULL_NAMES
        for statement in (f"{name} has {task}", f"{name} has no {task}")
    ]
    tokens = tokenizer(statements, padding=True, truncation=True, return_tensors="pt")
    tokens = {key: value.to(args.device) for key, value in tokens.items()}
    with torch.inference_mode():
        text_features = model.encode_text(**tokens)

    rows = []
    for sample in samples:
        case_id = sample["case_id"]
        image_path = os.path.join(image_dir, sample["image_file"])
        image = window_ct(load_volume(image_path), -500, 1000)
        image = to_multichannel(torch.from_numpy(image), 3).unsqueeze(0).to(args.device)
        with torch.inference_mode():
            image_features = model.encode_image(image)
            logits = model.logit_scale * image_features @ text_features.t()
            probabilities = logits.reshape(2, 4, 2).softmax(dim=-1)[..., 0].cpu()
        for task_index, task in enumerate(TASKS):
            for vessel_index, vessel in enumerate(VESSEL_NAMES):
                label_key = f"{vessel}_{task}"
                if label_key not in sample:
                    raise KeyError(f"Missing column {label_key!r} in {args.labels}")
                probability = float(probabilities[task_index, vessel_index])
                rows.append(
                    {
                        "case_id": case_id,
                        "image_file": sample["image_file"],
                        "center": sample.get("center", ""),
                        "vessel": vessel,
                        "task": task,
                        "true_label": int(sample[label_key]),
                        "predicted_probability": f"{probability:.8f}",
                        "predicted_label": int(probability >= 0.5),
                        "positive_logit": f"{float(logits[0, task_index * 8 + vessel_index * 2]):.8f}",
                        "negative_logit": f"{float(logits[0, task_index * 8 + vessel_index * 2 + 1]):.8f}",
                    }
                )
        print(f"[zero-shot] {case_id} finished", flush=True)

    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = [metric_row(rows, vessel, task) for task in TASKS for vessel in VESSEL_NAMES]
    with open(metrics_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)

    for metric in metrics:
        print(
            f"{metric['vessel']:3s} {metric['task']:8s} "
            f"AUC={metric['auc'] or 'NA':>8s} ACC={metric['accuracy']} F1={metric['f1'] or 'NA'}"
        )
    print(f"Predictions: {output_path}")
    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()
