# Notebooks used for the paper

These are the notebooks that produced the results in `results/`, with their outputs removed. Each was
run on Kaggle (GPU T4) except notebook 02, which ran on Google Colab. They call the scripts in the
repository root. Kaggle dataset names inside them (for the code and the prepared splits) refer to the
authors' private uploads, so change those paths to your own before running.

| Notebook | What it ran | Results folder(s) |
|---|---|---|
| 01_kaggle_stage1-2_baselines_teacher_fieldlitevit | data preparation, standard MobileViT-S, ResNet-50, ConvNeXt-Tiny, teacher, FieldLiteViT | `mobilevit_s_std`, `resnet50_std`, `convnext_tiny_std`, `teacher`, `fieldlitevit` |
| 02_colab_stage3_ablations | BAP-only ablation (row 5) | `abl_bap` |
| 03_kaggle_stage3_ablations_int8 | ablation rows 2-4 and 6, AugMix, RandAugment + mixup, EfficientNet-Lite0, ONNX export, INT8, CPU benchmarks | `abl_*`, `mobilevit_s_augmix`, `mobilevit_s_ramixup`, `effnet_lite0_std`, `results/int8` |
| 04_kaggle_remaining_baselines | DeiT-Tiny, EfficientFormer-L1, MobileNetV3-Large (and ViT-B/16 at 5e-4, which diverged) | `deit_tiny_std`, `efficientformer_l1_std`, `mnv3_large_std`, `vit_b16_lr5e-4_diverged` |
| 05_kaggle_vit_b16_lr5e-5 | ViT-B/16 at learning rate 5e-5 | `vit_b16_std` |
| 06_kaggle_controls_random_split_plain_backgrounds | random-split MobileViT-S, plain black and solid-colour backgrounds | `pv27random_mobilevit_s_std`, `abl_bg_black`, `abl_bg_solid` |

Run long notebooks with **Save Version → Save & Run All (Commit)**. Interactive (draft) sessions are
stopped by Kaggle when the browser is idle. `run_all.sh` runs the same experiments outside Kaggle.
