# Experiment log

The experiments roughly in the order they were run, including the ones that failed. The four main experiments are written up in the [main README](../README.md).

**How to read it**

- Differences are validation accuracy in percentage points (pp) against the baseline **of that session**, paired by seed. `se` is the standard error of the paired difference. A single seed has no `se`.
- The baseline moved forward as changes were adopted, so differences from different sections do not add up.
- **Kept** means the change is in the final recipe. "then" means it was kept at the time and replaced later.
- Names such as `s5b` match a file in [`configs/`](configs). The rows are in [`results/runs.csv`](../results/runs.csv); print a summary with `python results/summarize.py s5b`.
- `v34`–`v56` ran on Colab. Their rows are inside [`results/colab/`](../results/colab), one script per experiment.
- † only the summary was kept, so the raw rows are not in this repository.

## 1. Data path and first fast network

| Experiment | Question | Result | Kept |
|---|---|---|---|
| `s0`, `s1` | Is the GPU waiting for the CPU pipeline? | Augmentation on the GPU: 209.0 → 112.2 s, accuracy 66.89 → 67.10% (3 seeds) | yes |
| `s2` | Small early-pooling CNN, whitening, step-wise LR | 68.92% in 33.0 s, against 62.68% in 66.2 s for the baseline network at 12 epochs | then |
| `s3b` | Width of the last block: 256 / 384 / 512 / 768 | 67.81 / 69.23 / 69.80 / 71.59% in 29.6 / 32.7 / 35.8 / 44.3 s | 512 |
| `s4b` | Lookahead | +1.75 (se 0.27) | yes |
| `s4b` | Logit scale ×2 | +1.29 (se 0.31) | yes |
| `s4b` | Random shift of 2 px instead of 4 | +0.73 (se 0.17) | yes |
| `s5b` | Whitening layer replaced by a random, trained one | −1.69 (se 0.36) | no |
| `s5b` | Whitening layer trained after its initialization | −1.63 (se 0.32) | no |
| `s5b` | Test-time augmentation: none / flip / flip + shift | 71.20 / 72.67 / 73.11% | yes |
| `s6a` | Higher LR for BatchNorm biases: ×64 → ×16 | +0.73 (se 0.13) | yes |

## 2. Residual networks and training length

| Experiment | Question | Result | Kept |
|---|---|---|---|
| `c1b` | Residual blocks with 10 epochs | −1.0 to −1.5, they need more epochs (1 seed) | no |
| `c1b` | Cutout, 24 epochs | −0.8 to −0.9 (1 seed) | no |
| `c3a` | Dropout, mixup, 16 epochs | −0.3 and −0.9 (1 seed each) | no |
| `c3b`, `c4` | Residual 128-384-512, 32 epochs | 78.2–78.8% in 240–267 s | no, slow |
| `y1` | Residual 128-384-768, 24 epochs with low-resolution stages | 77.34 ± 0.31% in 105.5 s | no, slow |
| `f1`, `m1` | Fastest network above 50% | 53.94% in 3.99 s (1 seed) | no |
| `m1` | Strided convolution instead of pooling | −1.7 to −5.4 | no |
| `w1` | `torch.compile` with low-resolution stages | recompiles inside the timed part: 177.7 s instead of 20.8 s | no |
| `p1`, `q1` | Dropping GradScaler and other speed tricks | −2.6 s but −0.53 (se 0.17); only prefetching, fused SGD and whitening on 1,000 images cost nothing | partly |
| `x1` | Recipe of the public CIFAR-100 speedrun entry, 12 epochs | 74.54 ± 0.27% in 31.1 s (5 seeds) | yes |
| `r2` | Low-resolution stages (20 → 24 → 32 px) | 75.08% / 42.2 s → 74.52% / 32.0 s (1 seed) | yes |

## 3. Tuning the residual recipe

| Experiment | Question | Result | Kept |
|---|---|---|---|
| `v13` | Eigenvalue floor of the whitening: 0.05% → 1% | +0.52 (se 0.11), 4/4 seeds | yes |
| `v13` | Partial whitening (exponent 0.3 / 0.4 instead of 0.5) | −0.33 / −0.26 | no |
| `v14` | Epochs 9 / 10 / 11 / 12 | 73.84 / 74.20 / 74.11 / 74.94% | 12 |
| `v11` | Trained BatchNorm scale | +0.19 (se 0.16) | no |
| `v15`–`v18` | 25 optimizer, schedule and augmentation constants, 3 seeds each | most within ±0.3; the larger ones were all losses (no Nesterov −0.57, double jitter −0.61, no stem bias −0.50) | no change |
| `v19a`, `v20` | 3×3 whitening patches instead of 2×2 | +0.09 (se 0.25) for 16 filters; +0.23 for 27 filters, but +4.2 s | no |
| `v19b` | Other widths of blocks 1–3 | −0.05 to +0.29, up to +5.7 s | no |
| `s1p` | Other implementations of the pooling | same accuracy, 1.2 and 8.4 s slower | no |
| `s2p` | Lighter block 3 (1×1 convolution) | −0.67 (se 0.21), −2.6 s | no |
| `s3p` | EMA instead of Lookahead | −0.25 (se 0.20) | no |
| `v22` | Auxiliary classifier / SkipInit / ReLU | −1.02 / −1.15 / −1.57 | no |
| `fp4`–`fp6`, `v27` | Reflect padding of the input shift | +0.52 in the first session, +0.11 on new seeds with 10 epochs; about +0.5 with 12 epochs | yes |
| `fp6` | Reflect padding inside the network | −0.87, +11 s | no |
| `fp4` | SiLU instead of GELU | +0.07 (se 0.14) | no |
| `z1`–`z3` | 10-seed stability runs of three recipe versions | 74.52 ± 0.22 → 75.26 ± 0.17 → 75.64 ± 0.27%, no failed run | – |

## 4. Classical heads on the CNN features

| Experiment | Question | Result | Kept |
|---|---|---|---|
| `v21` | Ridge regression instead of the linear head | −0.96 (se 0.27) | no |
| `v21` | Averaging ridge / LDA with the linear head | −0.03 / +0.03 | no |
| `v21` | Averaging kNN with the linear head | +0.32 (se 0.12) | yes |
| `v24`, `v25` | kNN settings: first session, then new seeds | +0.51, then +0.34 | yes |
| `v25` | Half of the stored features | the gain disappears (−0.05) | no |
| `v26` | Also store mirrored images | +0.26 (3 seeds), +1.2 s | no |
| `v28` | 10 / 11 / 12 / 13 / 14 epochs, kNN on the last epoch's features | 74.77 / 74.87 / 74.84 / 75.19 / 75.34% | – |
| `v29` | Features from an extra clean pass over the training images | +0.36, 6/6 seeds | yes |
| `fp2` †, `fp3` †, `v29` | Test-time augmentation only for uncertain images | same accuracy, −0.75 s | yes |
| `v30` | PCA whitening of the features before the kNN | +0.31 (19 networks) | yes |
| `v32`, `v33` † | 5 neighbors instead of 10, on whitened features | +0.17 | yes |
| `v38`–`v40` | Also store the last epoch's augmented features | ≈ +0.12 (53 networks) | yes |
| `v41`, `v42`, `v44` | Penalty for hub points (CSLS) | +0.27 (se 0.03), 10/10 seeds | yes |
| `v48`, `v49` | Temperature 0.2 → 0.3 | +0.12 (se 0.04), 20 networks | yes |
| `v54` | k-means prototypes per class instead of all features | 1 / 4 / 16 / 64 / all 900: +0.06 / +0.26 / +0.32 / +0.74 / +1.33 | all |

## 5. Learning rate

| Experiment | Question | Result | Kept |
|---|---|---|---|
| `v34`, `v35`, `v37` | Learning rate ×1.5, with the kNN head | +0.36 (se 0.10), 27 seeds | yes |
| `v37` | Learning rate × weight decay, 2 × 2 | only the product matters for the network alone | – |
| `v36` | Epochs 10–16 at the higher learning rate | +0.23 pp and about +2.5 s per epoch | 12 |
| `v43`, `v45` | BatchNorm-bias LR ×32 → ×16 | +0.28 (se 0.08), 13/14 seeds | yes |
| `v51`, `v52` | The same change on new seeds | −0.54 on 4 seeds, +0.28 (se 0.12) on 10 others; +0.04 over all 14 | yes |
| `v46` | All changes of sections 4 and 5 together | +0.73 (se 0.10), 10/10 seeds | yes |
| `v47` | Learning rate ×2, lower bias LR | network −0.35, kNN gain larger, sum +0.08 (se 0.22) | no |
| `z4` | 10-seed stability run | 76.62 ± 0.50% in 29.4 s, no failed run | – |

## 6. Ideas that did not beat the recipe

| Experiment | Question | Result |
|---|---|---|
| `v53` | Squeeze-and-excitation | +0.06 (se 0.21), +2.6 s |
| `v53` | Online label smoothing | −0.40 (se 0.24) |
| `v55` | 8 extra RBF maps between blocks 2 and 3 | −0.02 (se 0.14), +4.1 s |
| `v56` | Separate classifier for max − mean pooling | +0.05 (se 0.15) with the kNN, +0.28 without |
| `v56` | Widening block 2 after its pooling | −0.45 (se 0.15), −0.7 s |
| `ab1`–`ab5` † | airbench94 architecture ported to CIFAR-100 | best 73.02 ± 0.22% in 68.4 s |
| `ext1`, `ext1b`, `ext1c` | No time limit: 128-384-768, 48 epochs | 79.75 ± 0.27% in ≈ 251 s (3 seeds), the highest accuracy of the project |
| `imp1`, `imp2` † | Width 768 | +0.63 and +6.9 s with 12 epochs; +0.43 and +1.3 s with 10 epochs |
| `mid1` † | Public entry with its own settings, same session | 74.92 ± 0.23% in 39.4 s, against 76.47 ± 0.22% in 31.2 s for the recipe at that time |
| `wh1` | 11 variants of the first layer | none better; least important directions only: −17.4 |
| `ar1` | Depthwise convolution in block 3 / all blocks | −1.0 / −2.7 to −3.0, −2.8 / −7.4 s |
| `ar2` | No BatchNorm in block 1 / in all residual blocks | −0.65 / −3.79 |
| `ar2` | Average pooling instead of max pooling | −1.89 (se 0.15) |
| `ar3` | Second residual unit in block 1 / 2 / 3 | 0.00 / −0.17 / −1.54, +2.9 to +5.1 s |
| `ar3` | MLP head | −2.17 (se 0.14) |
| `nw1` | Training on 75% of the images per epoch, mostly the hard ones | −0.56 (se 0.09), −4.9 s; about the same trade as training 10 epochs (−0.68, −4.9 s) |
| `nw1` | REX learning-rate schedule | −0.11 (se 0.11) |
| `cs1`, `cs1c`, `cs2c` | Cosine classifier at six scales | −0.82 to −6.24; 2 runs failed with non-finite scores |
| `kx1`, `kx1c`, `kx2c` | Adaptive kNN weight, other whitening exponents, query expansion, zoom at test time | −1.4 to +0.01 (30 networks) |
| `ens1` † | Averaging two models | +1.0 to +1.25, but twice the time |

## 7. kNN on more than one block (final version)

| Experiment | Question | Result | Kept |
|---|---|---|---|
| `ar1` | Block 2 features joined to the classifier and the kNN, without gradient | +0.67 (Colab), +0.53 (Kaggle) | then |
| `ar4` | The same together with width 768 and 10 epochs | does not add: +0.40, against +0.34 alone | no |
| `ar5` | Same networks, kNN on block 3 only or on blocks 2 + 3 | +0.62, 8/8 seeds; block 2 alone reaches 57.98% | yes |
| `ar6` | The same features for the kNN only | +0.58 (se 0.07), 8/8 seeds; the network stays identical | yes |
| `st1`, `z5` | Stability of that version | 77.09 ± 0.26% and 77.02 ± 0.30%, no failed run; also none at LR ×1.5 and ×0.67 | – |
| `kn1` | 25 other kNN settings | best +0.01 except adding block 1: +0.16 (se 0.06) | block 1 |
| `kn2` | Block 1 on new seeds | +0.11 (se 0.05), 7/10 seeds | yes |
| `bw1` | Whitening blocks 1–2 and block 3 separately; 30 new seeds, criterion fixed before the run | +0.17 alone, **+0.33 (se 0.05)** with block 1, 24 better / 4 worse | yes |
| `bw1` | Block 1 as a third part of equal weight | −0.25 (se 0.07) | no |
| `tm1` | Time of this last step, 8 alternating pairs | +0.15 s (se 0.04), +0.26 pp (se 0.10) | – |
| `ep1` | Final recipe with 12 / 16 / 24 / 40 / 70 / 125 epochs | 77.20 / 78.04 / 78.64 / 78.66 / 78.6 / 78.6% in 30 / 42 / 61 / 100 / 172 / 305 s | 12 |

`fin4` and `fin4c` compare the cleaned-up final code with the code that has all variants: the accuracies were identical on a GPU for 4 seeds. This was the version just before the last kNN change. The other sweeps in the CSV (`a1`, `c1a`, `c2a`, `c2b`, `s3`, `s4a`, `s5a`, `s6b`, `s6c`, `u1`, `v10`, `v12`, `v23`) are first scans and repeats of the questions above, many with one seed.

## Running an experiment again

```
python experiments/run.py experiments/configs/bw1.json
```

`run.py` covers training settings and refitted kNN heads. It does not cover the timing profiles (`r1`, `k1`), the comparison of test-time augmentation rules (`tg1`) and a few memory variants of `v48`, `v49` and `v56`.
