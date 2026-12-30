# Numbers reported in the paper, recomputed from the released predictions
Bootstrap resamples: 10000. All values are macro-F1 (%) unless stated.

## Scores of every run
| run | pv_test | pd_pool | pd_test | bg_reliance_pv | eib | pointing_game | deletion_auc | pd_ece | pd_aurc | pvrandom_test |
|---|---|---|---|---|---|---|---|---|---|---|
| MobileViT-S | 99.51 | 16.27 | 20.16 | 33.27 | 47.57 | 54.00 | 0.06 | 0.66 | 0.74 | -1.00 |
| ResNet-50 | 99.49 | 19.65 | 26.19 | 9.81 | 60.64 | 60.72 | 0.07 | 0.56 | 0.67 | -1.00 |
| ConvNeXt-Tiny | 99.73 | 17.57 | 24.21 | 51.62 | 61.01 | 67.75 | 0.05 | 0.69 | 0.74 | -1.00 |
| ViT-B/16 | 99.82 | 19.21 | 21.91 | 52.65 | -1.00 | -1.00 | -1.00 | 0.68 | 0.72 | -1.00 |
| DeiT-Tiny | 99.56 | 12.76 | 14.21 | 75.53 | -1.00 | -1.00 | -1.00 | 0.70 | 0.81 | -1.00 |
| EfficientNet-Lite0 | 99.48 | 15.51 | 18.55 | 17.10 | 63.46 | 73.60 | 0.07 | 0.58 | 0.73 | -1.00 |
| MobileNetV3-Large | 99.59 | 16.41 | 24.39 | 30.61 | 58.34 | 62.67 | 0.06 | 0.58 | 0.73 | -1.00 |
| EfficientFormer-L1 | 99.57 | 17.42 | 23.49 | 50.63 | -1.00 | -1.00 | -1.00 | 0.66 | 0.75 | -1.00 |
| MobileViT-S + AugMix | 99.61 | 14.58 | 16.02 | 33.86 | 47.50 | 56.97 | 0.06 | 0.67 | 0.76 | -1.00 |
| MobileViT-S + RandAugment/mixup | 99.56 | 16.74 | 23.03 | 31.75 | 52.86 | 59.70 | 0.06 | 0.56 | 0.71 | -1.00 |
| Teacher (ConvNeXt-Tiny + SPBR + BAP) | 99.60 | 23.13 | 28.95 | 0.29 | 81.59 | 87.39 | 0.07 | 0.62 | 0.65 | -1.00 |
| FieldLiteViT | 99.50 | 24.86 | 32.32 | 0.59 | 83.65 | 90.36 | 0.07 | 0.58 | 0.61 | -1.00 |
| Row 2: CS | 99.60 | 19.11 | 27.98 | 33.73 | 46.57 | 52.95 | 0.08 | 0.67 | 0.72 | -1.00 |
| Row 3: BR | 99.28 | 21.35 | 24.72 | 30.91 | 50.11 | 61.62 | 0.07 | 0.56 | 0.64 | -1.00 |
| Row 4: SPBR | 99.29 | 24.28 | 34.33 | 31.07 | 49.31 | 58.49 | 0.07 | 0.60 | 0.61 | -1.00 |
| Row 5: BAP | 99.48 | 14.81 | 17.29 | 0.63 | 76.25 | 82.66 | 0.07 | 0.63 | 0.75 | -1.00 |
| Row 6: SPBR + BAP | 99.36 | 24.21 | 30.84 | 0.62 | 83.09 | 90.55 | 0.07 | 0.54 | 0.61 | -1.00 |
| Row 8: SPBR(black) + BAP | 99.51 | 20.20 | 21.58 | 0.51 | 79.05 | 86.57 | 0.09 | 0.65 | 0.69 | -1.00 |
| Row 9: SPBR(solid) + BAP | 99.48 | 21.84 | 25.21 | 0.58 | 80.67 | 89.30 | 0.09 | 0.59 | 0.64 | -1.00 |
| MobileViT-S, random split | 99.81 | 16.09 | 18.67 | 32.03 | 48.08 | 56.58 | 0.06 | 0.67 | 0.73 | 99.46 |

## FieldLiteViT against the baselines (pd_pool)
| a | b | set | diff | ci_lo | ci_hi | a_right_b_wrong | b_right_a_wrong | mcnemar_p | holm_p |
|---|---|---|---|---|---|---|---|---|---|
| FieldLiteViT | MobileViT-S | pd_pool | 8.59 | 6.78 | 10.34 | 382 | 147 | 0.00 | 0.00 |
| FieldLiteViT | MobileViT-S + AugMix | pd_pool | 10.28 | 8.40 | 12.06 | 430 | 164 | 0.00 | 0.00 |
| FieldLiteViT | MobileViT-S + RandAugment/mixup | pd_pool | 8.13 | 6.30 | 9.92 | 391 | 181 | 0.00 | 0.00 |
| FieldLiteViT | MobileNetV3-Large | pd_pool | 8.45 | 6.69 | 10.17 | 383 | 137 | 0.00 | 0.00 |
| FieldLiteViT | EfficientNet-Lite0 | pd_pool | 9.35 | 7.57 | 11.09 | 378 | 136 | 0.00 | 0.00 |
| FieldLiteViT | DeiT-Tiny | pd_pool | 12.10 | 10.31 | 13.85 | 459 | 129 | 0.00 | 0.00 |
| FieldLiteViT | EfficientFormer-L1 | pd_pool | 7.45 | 5.61 | 9.26 | 365 | 152 | 0.00 | 0.00 |
| FieldLiteViT | ResNet-50 | pd_pool | 5.21 | 3.48 | 6.94 | 317 | 162 | 0.00 | 0.00 |
| FieldLiteViT | ConvNeXt-Tiny | pd_pool | 7.29 | 5.45 | 9.06 | 378 | 157 | 0.00 | 0.00 |
| FieldLiteViT | ViT-B/16 | pd_pool | 5.65 | 3.76 | 7.53 | 358 | 185 | 0.00 | 0.00 |

## FieldLiteViT against the baselines (pd_test)
| a | b | set | diff | ci_lo | ci_hi | a_right_b_wrong | b_right_a_wrong | mcnemar_p | holm_p |
|---|---|---|---|---|---|---|---|---|---|
| FieldLiteViT | MobileViT-S | pd_test | 12.16 | 5.96 | 17.56 | 35 | 12 | 0.00 | 0.01 |
| FieldLiteViT | MobileViT-S + AugMix | pd_test | 16.30 | 9.94 | 21.30 | 38 | 9 | 0.00 | 0.00 |
| FieldLiteViT | MobileViT-S + RandAugment/mixup | pd_test | 9.30 | 3.44 | 14.59 | 30 | 18 | 0.11 | 0.30 |
| FieldLiteViT | MobileNetV3-Large | pd_test | 7.94 | 2.58 | 12.99 | 28 | 11 | 0.01 | 0.05 |
| FieldLiteViT | EfficientNet-Lite0 | pd_test | 13.77 | 7.84 | 18.89 | 38 | 11 | 0.00 | 0.00 |
| FieldLiteViT | DeiT-Tiny | pd_test | 18.12 | 11.31 | 23.93 | 49 | 11 | 0.00 | 0.00 |
| FieldLiteViT | EfficientFormer-L1 | pd_test | 8.83 | 2.19 | 14.98 | 34 | 17 | 0.03 | 0.10 |
| FieldLiteViT | ResNet-50 | pd_test | 6.13 | -0.12 | 11.91 | 27 | 17 | 0.17 | 0.30 |
| FieldLiteViT | ConvNeXt-Tiny | pd_test | 8.12 | 1.07 | 14.72 | 38 | 24 | 0.10 | 0.30 |
| FieldLiteViT | ViT-B/16 | pd_test | 10.42 | 4.05 | 16.23 | 36 | 15 | 0.01 | 0.03 |

## Paired comparisons on the PlantDoc pool
| a | b | set | diff | ci_lo | ci_hi | a_right_b_wrong | b_right_a_wrong | mcnemar_p |
|---|---|---|---|---|---|---|---|---|
| Row 2: CS | MobileViT-S | pd_pool | 2.84 | 1.31 | 4.36 | 229 | 157 | 0.00 |
| Row 3: BR | MobileViT-S | pd_pool | 5.08 | 3.45 | 6.70 | 282 | 131 | 0.00 |
| Row 4: SPBR | MobileViT-S | pd_pool | 8.01 | 6.26 | 9.74 | 360 | 134 | 0.00 |
| Row 5: BAP | MobileViT-S | pd_pool | -1.46 | -2.81 | -0.10 | 135 | 160 | 0.16 |
| Row 6: SPBR + BAP | MobileViT-S | pd_pool | 7.95 | 6.20 | 9.65 | 403 | 128 | 0.00 |
| FieldLiteViT | MobileViT-S | pd_pool | 8.59 | 6.78 | 10.34 | 382 | 147 | 0.00 |
| Row 4: SPBR | Row 2: CS | pd_pool | 5.17 | 3.41 | 6.87 | 335 | 181 | 0.00 |
| Row 4: SPBR | Row 3: BR | pd_pool | 2.93 | 1.24 | 4.63 | 252 | 177 | 0.00 |
| Row 6: SPBR + BAP | Row 4: SPBR | pd_pool | -0.06 | -1.47 | 1.36 | 190 | 141 | 0.01 |
| FieldLiteViT | Row 6: SPBR + BAP | pd_pool | 0.65 | -0.80 | 2.05 | 137 | 177 | 0.03 |
| FieldLiteViT | Teacher (ConvNeXt-Tiny + SPBR + BAP) | pd_pool | 1.73 | 0.13 | 3.39 | 229 | 158 | 0.00 |
| Row 6: SPBR + BAP | Teacher (ConvNeXt-Tiny + SPBR + BAP) | pd_pool | 1.09 | -0.66 | 2.84 | 268 | 157 | 0.00 |
| Teacher (ConvNeXt-Tiny + SPBR + BAP) | ConvNeXt-Tiny | pd_pool | 5.56 | 3.77 | 7.27 | 298 | 148 | 0.00 |
| ConvNeXt-Tiny | MobileViT-S | pd_pool | 1.30 | -0.25 | 2.81 | 187 | 173 | 0.49 |
| ResNet-50 | MobileViT-S | pd_pool | 3.38 | 1.92 | 4.84 | 212 | 132 | 0.00 |
| MobileViT-S + AugMix | MobileViT-S | pd_pool | -1.69 | -3.10 | -0.27 | 141 | 172 | 0.09 |
| MobileViT-S + RandAugment/mixup | MobileViT-S | pd_pool | 0.47 | -0.84 | 1.83 | 155 | 130 | 0.16 |
| Row 8: SPBR(black) + BAP | MobileViT-S | pd_pool | 3.93 | 2.30 | 5.55 | 259 | 156 | 0.00 |
| Row 9: SPBR(solid) + BAP | MobileViT-S | pd_pool | 5.57 | 4.00 | 7.11 | 285 | 112 | 0.00 |
| Row 6: SPBR + BAP | Row 9: SPBR(solid) + BAP | pd_pool | 2.38 | 0.82 | 3.88 | 253 | 151 | 0.00 |
| Row 6: SPBR + BAP | Row 8: SPBR(black) + BAP | pd_pool | 4.01 | 2.27 | 5.75 | 338 | 166 | 0.00 |
| Row 9: SPBR(solid) + BAP | Row 8: SPBR(black) + BAP | pd_pool | 1.64 | 0.15 | 3.12 | 207 | 137 | 0.00 |

## Accuracy at equal coverage (PlantDoc pool)
| run | coverage | n | accuracy |
|---|---|---|---|
| ResNet-50 | 0.07 | 168 | 51.19 |
| ResNet-50 | 0.10 | 250 | 48.80 |
| ResNet-50 | 0.24 | 613 | 39.48 |
| ConvNeXt-Tiny | 0.07 | 168 | 33.93 |
| ConvNeXt-Tiny | 0.10 | 250 | 35.60 |
| ConvNeXt-Tiny | 0.24 | 613 | 31.97 |
| MobileViT-S | 0.07 | 168 | 29.17 |
| MobileViT-S | 0.10 | 250 | 31.60 |
| MobileViT-S | 0.24 | 613 | 30.34 |
| FieldLiteViT | 0.07 | 168 | 48.21 |
| FieldLiteViT | 0.10 | 250 | 50.00 |
| FieldLiteViT | 0.24 | 613 | 46.98 |

## Leakage effect of a random split
- random-split test images with a near-duplicate in random-split training: 53 of 5527
- accuracy on those images: 100.00%; on the rest: 99.67%
- macro-F1, random split (own test): 99.46; group-wise split: 99.51

## Per-crop macro-F1 (PlantDoc pool)
| crop | classes | MobileViT-S | FieldLiteViT | PlantDoc images |
|---|---|---|---|---|
| Apple | 3 | 20.75 | 30.82 | 270 |
| Bell pepper | 2 | 25.50 | 56.79 | 129 |
| Corn | 3 | 23.89 | 32.09 | 364 |
| Grape | 2 | 48.07 | 51.69 | 132 |
| Potato | 2 | 21.06 | 20.91 | 210 |
| Tomato | 8 | 15.44 | 26.21 | 708 |
| Single-class crops | 7 | 19.05 | 28.45 | 690 |
