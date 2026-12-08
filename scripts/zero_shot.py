#!/usr/bin/env python3
"""Zero-shot vessel abnormality scoring for one CCTA volume."""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoTokenizer

from unrealclip import UnrealCLIP
from unrealclip.data import load_volume, to_multichannel, window_ct
from unrealclip.models.pu_supervision import VESSEL_FULL_NAMES, VESSEL_NAMES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True, help=".nii, .nii.gz, .npy or .pt volume")
    parser.add_argument("--text-model", default="bert-base-uncased")
    parser.add_argument("--finding", default="stenosis or plaque")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output")
    args = parser.parse_args()

    model = UnrealCLIP.from_checkpoint(
        args.checkpoint, text_model=args.text_model, device=args.device
    )
    tokenizer = AutoTokenizer.from_pretrained(args.text_model)
    image = window_ct(load_volume(args.image), -500, 1000)
    image = to_multichannel(torch.from_numpy(image), 3).unsqueeze(0).to(args.device)

    statements = [
        statement
        for name in VESSEL_FULL_NAMES
        for statement in (f"{name} has {args.finding}", f"{name} has no {args.finding}")
    ]
    tokens = tokenizer(statements, padding=True, truncation=True, return_tensors="pt")
    tokens = {key: value.to(args.device) for key, value in tokens.items()}
    with torch.inference_mode():
        image_features = model.encode_image(image)
        text_features = model.encode_text(**tokens)
        logits = model.logit_scale * image_features @ text_features.t()
        probabilities = logits.reshape(4, 2).softmax(dim=-1)[:, 0]

    results = [
        {
            "vessel": vessel,
            "abnormal_probability": float(probability),
            "positive_logit": float(logits[0, 2 * index]),
            "negative_logit": float(logits[0, 2 * index + 1]),
        }
        for index, (vessel, probability) in enumerate(zip(VESSEL_NAMES, probabilities.cpu()))
    ]
    rendered = json.dumps(results, indent=2)
    print(rendered)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(rendered + "\n")


if __name__ == "__main__":
    main()
