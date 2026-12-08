# UnrealCLIP

**UnrealCLIP** is a coronary-specific 3D vision–language model for comprehensive CCTA understanding. It introduces **progressive unreality supervision** to learn fine-grained semantic discrimination from counterfactual–text pairs.

- **VAG-Supervision** — aligns CCTA images with structured descriptions of LM, LAD, LCX, and RCA for localized vessel-level learning.
- **PU-Supervision** — combines assertion flipping with 11 graded semantic modifiers and continuous matching labels in `[0, 1]`.
- **Adaptive Sampler** — tracks per-bucket loss with an EMA and progressively samples harder counterfactuals while retaining exposure to easy buckets.
- **Zero-shot evaluation** — supports patient- and vessel-level stenosis/plaque detection task-specific fine-tuning.

The model uses a 3D Swin Transformer image encoder and a BERT text encoder. Its training objective is `L = L_CLIP + 0.2 * L_PU`, with `n_flip=2`, `K=5`, EMA `alpha=0.9`, temperature `1.0`, and uniform weight `0.3` by default.

---

## Installation

```bash
conda create -n unrealclip python=3.10 -y
conda activate unrealclip
pip install -r requirements.txt
pip install -e .
```

To download the released checkpoint and demo samples, install the Hug Face CLI:

```bash
pip install -U "huggingface_hub[cli]"
```

---

## Quick start

### 1. Twenty-case zero-shot demo

The 20 demo samples are hosted separately on Hugging Face:

You can manually download the [pretrained checkpoint](https://huggingface.co/99xy/UnrealCLIP/resolve/main/model.safetensors) the [20 demo samples](https://huggingface.co/99xy/UnrealCLIP/tree/main/samples) from Hugging Face.

Place `model.safetensors` under `weights/`, and place the downloaded sample files under `samples/`. Alternatively, download both from the repository root using the Hugging Face CLI:

```bash
# Download the pretrained model to weights/model.safetensors
huggingface-cli download 99xy/UnrealCLIP model.safetensors --local-dir weights

# Download 20 demo volumes and their labels to samples/
huggingface-cli download 99xy/UnrealCLIP --include "samples/*" --local-dir .
```

The downloaded data contains:

```text
samples/
├── images/
│   ├── case_01.nii
│   ├──│   └── case_20.nii
└── labels.csv
```

Run the zero-shot evaluation:

```bash
python scripts/zero_shot_batch.py \
  --checkpoint weights/model.safetensors \
  --text-model bert-base-uncased \
 --labels samples/labels.csv \
  --device cuda
```

The demo evaluates 20 CCTA volumes on 8 vessel-level tasks (4 vessels × stenosis/plaque). It writes 160 predictions to `samples/predictions.csv` and task summaries to `samples/metrics.csv`.

The 20 demo cases contain 10 negative and 10 positive examples per task. They were deliberately selected for good demonstration performance; their metrics are not an unbiased benchmark.

### 2. Single-volume inference

```
python scripts/zero_shot.py \
  --checkpoint weights/model.safetensors \
  --text-model bert-base-uncased \
  --image your_path/to/ccta.nii.gz \
  --finding "stenosis or plaque" \
  -- cuda
```

The script reports positive-versus-negative softmax probabilities for LM, LAD, LCX, and RCA. Input volumes must already be cardiac-cropped and resampled to the training resolution. Intensities are clipped to `[-500, 1000] HU`, mapped to `[0, 1]`, and repeated across three channels.

### 3. Python feature extraction

```python
from unrealclip import UnrealCLIP

model = UnrealCLIP.from_checkpoint(
    "weights/model.safetensors    text_model="bert-base-uncased",  # or your_path/to/bert-base-uncased
    device="cuda",
)

image_features = model.encode_image(images)        # (B, 768), L2-normalized
text_features = model.encode_text(input_ids, attention_mask)
volume_features = model.extract_features(images)  # (B, 102), before projection
```

Checkpoint loading is strict and reports missing, unexpected, and shape-mismatched tensors. A `config.json` next to the checkpoint is loaded automatically when available.

---

## Data formats

**Pretraining** — a JSON with `train` / `test` splits:

```json
{
  "train": [
    {
      "image": "your_path/to/ccta.nii.gz",
      "text": "your_path/to/report.txt",
      "vessels": [0, 1, 0, ]
    }
  ],
  "test": []
}
```

`vessels` contains binary abnormality labels in **LM/LAD/LCX/RCA** order. The collator converts them into `[vessel] has (no) stenosis or plaque` statements.

Instead of `vessels`, a record may contain four pre-extracted `vessel_texts`. Inline report text can be supplied with `report` instead of a report file through `text`. Images may be `.nii`, `.nii.gz`, `.npy`, or `.pt`; reports are tokenized to 512 tokens and VL-Texts to 64 tokens.

**Zero-shot batch evaluation** — a CSV with `case_id`, `image_file`, and these label columns:

```text
LM_stenosis, LM_plaque,
LAD_stenosis, LAD_plaque,
LCX_stosis, LCX_plaque,
RCA_stenosis, RCA_plaque
```

Images are read from `images/` next to the CSV by default. After downloading the demo data, see `samples/labels.csv` for a complete example.

You can also specify custom paths:

```bash
python scripts/zero_shot_batch.py \
  --checkpoint weights/model.safetensors \
  --text-model bert-base-uncased \
 --labels your_path/to/labels.csv \
  --image-dir your_path/to/images \
  --output your_path/to/predictions.csv \
  --metrics your_path/to/metrics.csv \
  --device cuda
```

---

## Pretraining

Edit theyour_path/...` placeholders in `configs/pretrain.yaml`, then run on four GPUs:

```bash
torchrun --nproc_per_node=4 scripts/pretrain.py --config configs/pretrain.yaml
```

To initialize from the released checkpoint:

```bash
torchrun --nproc_per_node=4 scripts/pretrain.py \
  --config configs/pretrain.yaml \
  --set init_checkpoint=weights/model.safetensors
```

The default schedule uses a per-GPU batch size of 6, AdamW, learning rate `1e-5`, cosine decay, and 3% warmup for 200k steps Checkpoints are written to:

```text
outputs/unrealclip/checkpoint-<step>/
├── config.json
├── model.safetensors
└── sampler.json
```

The checkpoint key layout is:

```text
vision_encoder.model.*
language_encoder.*
_vision_proj.{weight,bias}
mm_language_proj.{weight,bias}
logit_scale
```

---

## Weights and demo samples

The pretrained checkpoint and demo samples are hosted on Hugging Face ([99xy/UnrealCLIP](https://huggingface.co/99xy/UnrealCLIP/tree/main)):

| Artifact | Purpose | Download |
|---|---|---|
| `model.safetensors` | UnrealCLIP pretrained vision–language model | [Download](https://huggingface.co/99xy/UnrealCLIP/resolve/main/model.safetensors)| `samples/` | 20 anonymized CCTA volumes and zero-shot labels | [Browse](https://huggingface.co/99xy/UnrealCLIP/tree/main/samples) |

To download only the checkpoint:

```bash
huggingface-cli download 99/UnrealCLIP model.safetensors --local-dir weights
```

To download only the demo samples:

```bash
huggingface-cli download 99xy/UnrealCLIP --include "samples/*" --local-dir .
```

---

## Repository layout

```text
UnrealCLIP/
├── unrealclip/
│   ├── models/        # Swin3D, UnrealCLIP, VAG/PU-Supervision, Adaptive Sampler
│   ├── data/          # CCTA preprocessing, dataset, main-process PU collator
│   ├── engine/        # pretraining loop and optimization utilities
│   └──/         # config, seed, checkpoint I/O, distributed helpers
├── configs/           # ready-to-edit YAML configs
├── scripts/           # pretraining and zero-shot CLI entry points
└── weights/           # place model.safetensors here (not tracked by Git)
```

The `samples/` directory is created locally when downloading the demo data from Hugging Face; it is not part of the GitHub repository.

---

## Configuration

All training configs live in `configs/*.yaml`. External data and model paths use `your_path/...` placeholders repository-relative paths such as `weights/`, `samples/`, and `outputs/` work from the repository root.

The pretraining script accepts `--set key=value` overrides:

```bash
python scripts/pretrain.py \
  --config configs/pretrain.yaml \
 --set data_path=your_path/to/ccta_pairs.json \
  --set text_model=your_path/to/bert-base-uncased
```

---

## License

Code is released for research use. The 20 anonymized demo volumes and their labels are hosted separately on Hugging Face and are not included in the GitHub repository. Other medical images and reports are not included. Edit the `your_path/...` placeholders to use your own data. Model outputs are research results, not standalone clinical diagnoses.
