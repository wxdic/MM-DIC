# MMDIC

**Multi-scale dense matching for digital image correlation (DIC).**

MMDIC predicts dense two-channel displacement fields (`u`, `v`) between a
reference image and a deformed/target image using a coarse-to-fine matching
pipeline:

1. **Shared encoder** — a ResNet-style backbone extracts features at 1/4 and
   1/2 resolution; a Swin-style transformer enhances both scales.
2. **Coarse global matching** — full-image correlation matching at 1/4
   resolution.
3. **Mid-resolution refinement** — a correlation pyramid and recurrent GRU
   update block refine the displacement at 1/2 resolution.
4. **Full-resolution refinement** — a lightweight feature extractor and a
   subpixel-aware (9×9, 0.25 px step) local correlation operator refine the
   displacement at the original resolution.

## Repository layout

```
.
├── train.py             # training entry point
├── run_experiments.py   # public-test experiments entry point
├── infer.py             # single image-pair inference
├── mmdic/               # model and utility package
│   ├── model.py         # MMDIC network
│   ├── encoder.py       # multi-scale feature encoder
│   ├── attention.py     # transformer encoder
│   ├── matcher.py       # coarse correlation matching
│   ├── correlation.py   # correlation pyramids and local correlation
│   ├── refinement.py    # recurrent update blocks
│   ├── geometry.py      # warping and sampling helpers
│   ├── features.py      # feature and image helpers
│   ├── ops.py           # padding and grid utilities
│   ├── losses.py        # masked EPE + displacement-gradient loss
│   ├── data.py          # dataset and data loader helpers
│   ├── logger.py        # tensorboard logger
│   ├── distributed.py   # distributed training helpers
│   └── io.py            # path and argument utilities
├── experiments/
│   ├── cases.py         # rotation / tension / Star5 / crack experiments
│   └── metrics.py       # validation metrics
├── scripts/             # shell entry points
├── dataset/         # training and validation data (not included)
├── test/            # sample test image pairs
└── checkpoints/
```

## Installation

```bash
pip install -r requirements.txt
```

A CUDA-enabled PyTorch build is recommended for training. The inference script
also supports CPU execution (`--device cpu`).

## Data format

Training and validation pairs use three files per sample:

```
REF00000.bmp   reference image (grayscale)
TAR00000.bmp   deformed/target image (grayscale)
DEF00000.bin   float32 ground-truth displacement, shape (2, H, W), stored as [u; v]
```

- Training set: `dataset/train` (3200 pairs)
- Validation set: `dataset/eval` (320 pairs)

## Training

```bash
bash scripts/train.sh
```

or directly:

```bash
python train.py \
  --checkpoint_dir runs/mmdic \
  --stage speckle \
  --batch_size 12 \
  --val_dataset speckle \
  --lr 2e-4 \
  --num_transformer_layers 16 \
  --num_scales 2 \
  --upsample_factor 2 \
  --attn_splits_list 2 8 \
  --corr_radius_list -1 4 \
  --num_steps 100000
```

Checkpoints are written to `--checkpoint_dir`.

## Inference

Single image pair:

```bash
python infer.py \
  --ref test/rotation/ref_128.bmp \
  --tar test/rotation/def_128_rot10.bmp \
  --checkpoint checkpoints/step_020000.pth \
  --output_dir results/rotation
```

The output directory receives `u.csv` and `v.csv`. Inputs whose dimensions are
not divisible by 16 are automatically padded and cropped back.

Run the public test experiments:

```bash
bash scripts/experiments.sh
```

or:

```bash
python run_experiments.py \
  --checkpoint checkpoints/step_020000.pth \
  --exp_type rotation tension star5 \
  --num_transformer_layers 12 \
  --num_scales 2 \
  --upsample_factor 2 \
  --attn_splits_list 2 8 \
  --corr_radius_list -1 4
```

## Pretrained checkpoint

`checkpoints/step_020000.pth` uses the default architecture configuration:
12 transformer layers, `corr_levels=2`, `corr_radius=4`, `iters=12`, and
`refine_iters=6`.

## License and acknowledgements

This repository is released under the Apache License 2.0 (see `LICENSE`).
Some modules are adapted from earlier open-source projects; see
`THIRD_PARTY_NOTICES.md` for their copyright notices and licenses. If you use
this work in a paper, please also cite the prior work that your method builds
on as required by normal academic practice.
