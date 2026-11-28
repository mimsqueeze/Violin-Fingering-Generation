# Violin Fingering Generation

Personalized violin fingering generation from symbolic sheet music using a future-context autoregressive Transformer, physical validity masking, and LoRA + prefix tuning. Built in Fall 2025 for **CMSC838B: Differentiable Programming** under Dr. Ming Lin at the University of Maryland.

[Full Report (PDF)](CMSC838B_Final_Report.pdf) · [Read on Overleaf](https://www.overleaf.com/read/tkgcrfxptrzj#61e195)

![Violin Fingering Generation — Base Model vs. LoRA Beginner on Bach BWV 1004](docs/violin-fingering-teaser.gif)

## Abstract

In this work, we present a method for generating personalized violin fingerings for symbolic sheet music conditioned on user preferences. Recent work has explored this problem via statistical methods or BLSTM networks, while here we explore the Transformer architecture on differentiable symbolic note representations extracted from MusicXML. We iteratively refine the architecture to jointly predict valid `(string, finger)` pairs autoregressively with future-note context, apply LoRA and prefix tuning for player-preference conditioning, and present qualitative results on solo violin repertoire. Our main finding is that the primary limitation for any method on this task is the lack of a large, comprehensive violin fingering dataset with preference labels—pointing toward data collection pipelines or self-supervised pretraining on unlabeled scores as key future directions.

## Method & Results

- **Differentiable symbolic tokens:** Each note's `(pitch, start, duration, beat_type)` and prior fingering context are embedded and projected into a 32-note Transformer encoder window.
- **Autoregressive future-context prediction:** Predicts the middle note (`N // 2`) conditioned on past predicted fingerings and unmasked future notes—capturing how violinists shift ahead of upcoming passages (~0.64 test F1 on TNUA).
- **Physical validity mask:** Constrains joint `string × finger` logits to ergonomically reachable combinations for every MIDI pitch (G3–E7), eliminating impossible fingerings.
- **Personalization (LoRA + prefix tuning):** Prepends a learnable condition token across 9 preference combinations (`beginner / medium / advanced` × `less / normal / more shifting`) with low-rank adapters (~0.95 F1 on labeled preference classes; full violin concerto inference in under 20 seconds).

## Usage

```bash
pip install -r requirements.txt

# 1. (Optional) Regenerate validity masks and dataset preference labels
python generate_mask.py
python data_stats.py

# 2. Train the base Transformer on the TNUA dataset
python my_model.py

# 3. Fine-tune with LoRA + prefix tokens for user preferences
python lora_finetune.py --base-model ./model_transformer/<checkpoint>.pt

# 4. Run autoregressive inference and export annotated MusicXML
python run_inference.py \
  --checkpoint ./lora_prefix_models/<lora_checkpoint>.pt \
  --csv ./TNUA_violin_fingering_dataset/vio1_bach1.csv \
  --level beginner \
  --shift "less shifting"
```

To convert your own MusicXML file (`.mxl`) into the CSV note format expected by `run_inference.py`:

```bash
python mxl_to_csv.py path/to/score.mxl
```

## Repository Structure

```text
Violin-Fingering-Generation/
├── my_model.py                    # Base future-context autoregressive Transformer + training loop
├── lora_finetune.py               # LoRA + prefix-token preference fine-tuning
├── run_inference.py               # Sliding-window autoregressive inference & MusicXML export
├── generate_mask.py               # Physical violin (string, finger) validity mask generator
├── data_stats.py                  # TNUA position/shifting statistics & preference labeling
├── mxl_to_csv.py                  # MusicXML (.mxl) to CSV note-table converter
├── fingering_masks/               # Precomputed pitch-to-(string, finger) lookup masks
├── analysis/                      # Position distribution plot, statistics, and piece_labels.csv
├── TNUA_violin_fingering_dataset/ # 10 violin pieces × 10 performers (CSV note tables)
├── docs/violin-fingering-teaser.gif
├── CMSC838B_Final_Report.pdf      # Full course project report
└── requirements.txt
```
