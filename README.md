# CIFAR-100 in 30 seconds on one T4

Final project for EECE312 Introduction to Machine Learning (POSTECH, 2026). The task: train a CIFAR-100 classifier from scratch on a single Kaggle T4, as accurate **and** as fast as possible.

| | Validation accuracy | Time | Runs |
|---|---|---|---|
| Course baseline | 66.89 ± 0.18% | 209.0 s | 3 seeds |
| **This repository** | **77.42 ± 0.38%** | **30.1 s** | 8 seeds |

That is +10.5 percentage points (pp) in about 1/7 of the time. The submitted run (seed 0) had 78.08% on validation and 77.09% on the private test images (7,000); the 3,000 public ones gave 78.63%.

<img src="figures/path.png" width="620" alt="Validation accuracy against time for each version, from the baseline to the final recipe">

## Contents

- [The task and its rules](#the-task-and-its-rules)
- [How it works](#how-it-works)
- [What each experiment gained](#what-each-experiment-gained)
- [Experiment 1: the GPU was waiting for data](#experiment-1-the-gpu-was-waiting-for-data)
- [Experiment 2: a first layer that is computed, not trained](#experiment-2-a-first-layer-that-is-computed-not-trained)
- [Experiment 3: kNN on the CNN features](#experiment-3-knn-on-the-cnn-features)
- [Experiment 4: learning rate and weight decay](#experiment-4-learning-rate-and-weight-decay)
- [Where to stop: epochs and width](#where-to-stop-epochs-and-width)
- [What the final network learned](#what-the-final-network-learned)
- [What did not work](#what-did-not-work)
- [How far this was verified](#how-far-this-was-verified)
- [Run it](#run-it)
- [Full experiment log](experiments/README.md) (about 100 comparisons)

## The task and its rules

| | |
|---|---|
| Hardware | One NVIDIA T4 on Kaggle, preinstalled packages only |
| Limits | At least 50% accuracy on the private test images and at most 300 s. Missing either one gives zero points for both accuracy and speed |
| Score | Accuracy and speed count equally, each measured against the best student |
| From scratch | No pretrained models, no external or generated data, nothing learned in an earlier run |
| Data | Fixed split: 45,000 training, 5,000 validation (50 per class), 10,000 test. Settings are chosen on the validation images only |
| Counted as time | Anything fitted to the training data, all training including loading and augmentation, and the test predictions |
| Not counted | Download, first loading of the data, random initialization, warm-up, validation |
| Fixed code | Data split, seeds, timing and evaluation could not be changed |
| Final grading | Average of three runs by the course staff with undisclosed seeds |

What this meant for the design:

- The whitening filters, the stored kNN features and the extra test-time predictions all cost time. So the filters are computed from 1,000 images, and only uncertain images are predicted again.
- One failed run out of three would lose both scores. So the recipe was run on many seeds and with a wrong learning rate before it was used.
- Accuracy and time have to be traded against each other. 1 pp was taken to be worth 9 s, from the scoring formula and a guess of the best results in the class (75–85% accuracy, 3–30 s). A change that costs more time than that was dropped.

## How it works

1. Raw images go to the GPU in whole batches. Shift, flip and color changes are done there.
2. The first layer is a 2×2 convolution with 24 filters computed by PCA whitening. It is not trained.
3. Three residual blocks with 64, 256 and 512 channels. 4.78 M parameters in total.
4. 12 epochs with batch size 1000. The images grow from 20 to 24 to 32 px during training, so early epochs are cheap.
5. In the last epoch the features of the training images are stored. A 5-nearest-neighbor vote on them is added to the output of the linear classifier.
6. At test time only the less certain images are predicted again with a flip or a shift.

The residual blocks and the growing image size come from a public CIFAR-100 speedrun entry (see [Credits](#credits)).

## What each experiment gained

| | Change | Accuracy | Time | Evidence |
|---|---|---|---|---|
| 1 | Augmentation moved from the CPU to the GPU | no change | 209.0 → 112.2 s (−46%) | 3 seeds |
| 2 | Whitening layer kept fixed, instead of a random trained layer | +1.69 pp | none | 3 seeds, se 0.36 |
| 2 | Weak directions limited (eigenvalue floor 1%) | +0.52 pp | none | 4 seeds, se 0.11 |
| 3 | kNN on block 3 added to the classifier | +1.32 pp | ≈ +2 s for all kNN steps | 9 networks |
| 3 | Block 2 features added | +0.62 pp | | same networks, se 0.10 |
| 3 | Block 1 added, blocks whitened in two parts | +0.33 pp | +0.15 s | 30 new seeds, se 0.05 |
| 4 | Learning rate ×1.5 | +0.36 pp | none | 27 seeds, se 0.10 |

Each difference is against the same network without that change, on the same seeds. `se` is the standard error. Experiments 1 and 2 used earlier networks, so the rows do not add up to the total.

The recipe itself moved like this. The rows come from different sessions, so differences of a few tenths between neighbors are not exact.

| Version | Accuracy | Time | Seeds |
|---|---|---|---|
| Course baseline | 66.89 ± 0.18% | 209.0 s | 3 |
| GPU data path | 67.10 ± 0.10% | 112.2 s | 3 |
| Small fast CNN, fixed whitening, step-wise learning rate, label smoothing, flip at test time | 68.92% | 33.0 s | 1 |
| Last block 512 wide, Lookahead, larger logit scale, shift 2 px, 10 epochs | 72.67 ± 0.24% | 33.9 s | 3 |
| Residual blocks and growing images from the public entry, 12 epochs | 74.54 ± 0.27% | 31.1 s | 5 |
| Whitening eigenvalue floor 1% | 74.94 ± 0.30% | 27.0 s | 3 |
| kNN on block 3, reflect padding, test-time augmentation only for uncertain images | 75.64 ± 0.27% | 29.7 s | 10 |
| Learning rate ×1.5, lower BatchNorm-bias rate, larger kNN memory | 76.62 ± 0.50% | 29.4 s | 10 |
| kNN on blocks 1–3, whitened in two parts (**final**) | **77.42 ± 0.38%** | **30.1 s** | 8 |

## Experiment 1: the GPU was waiting for data

**Question.** The baseline prepares every image on the CPU. Is that the bottleneck?

**Result.** Yes. 58% of an epoch was waiting (6.57 of 11.26 s). With whole batches augmented on the GPU it is 8% (0.44 of 5.56 s).

| | Accuracy | Total time | Waiting |
|---|---|---|---|
| CPU, image by image | 66.89 ± 0.18% | 209.0 ± 3.3 s | 58% |
| GPU, batch by batch | 67.10 ± 0.10% | 112.2 ± 2.2 s | 8% |

<img src="figures/exp1_epoch.png" width="560" alt="Time of one epoch split into GPU compute and waiting">

More loader workers are not enough: loading alone took 18.6 / 10.6 / 7.9 s per epoch with 0 / 2 / 4 workers, while the GPU needs about 5 s.

The learned features are also the same: a linear classifier on them gets 56.0 and 56.4%.

## Experiment 2: a first layer that is computed, not trained

**Question.** Neighboring pixels are almost equal, so small image patches vary a lot in a few directions and very little in the others. Whitening rescales all directions to the same size. Should this layer be trained further, like the rest of the network?

**Result.** No. Training it loses the whole benefit.

| First layer | Accuracy | Against fixed |
|---|---|---|
| Whitening, fixed | **72.67 ± 0.24%** | |
| Whitening, then trained | 71.04 ± 0.38% | −1.63 (se 0.32) |
| Random, trained | 70.98 ± 0.42% | −1.69 (se 0.36) |

<img src="figures/exp2_spectrum.png" width="560" alt="Output variance of the first layer per input direction, fixed and trained">

**Why.** The weakest direction has 1/15,000 of the variance of the strongest. Its gradient is too small to resist weight decay, so the trained layer forgets it. In the weakest directions, weight decay alone predicts that 0.26% of the output variance is left, and the measurement is 0.25% and 0.29%.

**Follow-up.** Dividing by a very small eigenvalue also amplifies noise. A floor of 1% of the largest eigenvalue instead of 0.05% gave +0.52 pp, better on 4 of 4 seeds.

## Experiment 3: kNN on the CNN features

**Question.** Can a classical method add something to the linear classifier of the CNN, using features the network has already computed?

**Result.** Replacing the classifier did not help: ridge regression was 0.96 pp worse. Averaging it with ridge or LDA changed nothing (−0.03 / +0.03). A kNN vote did help.

<img src="figures/exp3_blocks.png" width="600" alt="Accuracy without kNN and with kNN on block 3, blocks 2 to 3 and blocks 1 to 3">

All four rows use the same 9 trained networks, so only the head differs.

**Why kNN and not another linear method.** The classifier describes each class with one direction. kNN keeps every training image. Replacing the images of a class by a few k-means centers shows how much that matters:

<img src="figures/exp3_prototypes.png" width="520" alt="Accuracy with 1, 4, 16, 64 k-means centers per class and with all stored features">

One center per class gives +0.06 pp, 64 give +0.74, all 900 stored features give +1.33.

**Last step.** Blocks 1–2 and block 3 are whitened separately, so the large block 3 does not dominate the distance. 30 new seeds, with the decision rule written down before the run: 77.11 → 77.43%, +0.33 pp (se 0.05), better on 24 seeds and worse on 4.

## Experiment 4: learning rate and weight decay

**Question.** With BatchNorm, the size of the weights does not change the output, and theory says that the product learning rate × weight decay sets the effective step. Is that true here?

| Learning rate, weight decay | Product | Network only | With kNN |
|---|---|---|---|
| ×1, ×1 | 1 | 75.03% | 75.78% |
| ×1.5, ×⅔ | 1 | 75.03% | 75.87% |
| ×1, ×1.5 | 1.5 | 75.26% | 75.96% |
| **×1.5, ×1** | 1.5 | 75.23% | **76.23%** |

8 seeds each.

**Result.** For the network alone, yes: settings with the same product differ by 0.01 (se 0.06) and 0.03 pp (se 0.17), and a 1.5 times larger product gives +0.22 pp (se 0.10). With the kNN head, raising the learning rate looks better than raising the weight decay, by 0.27 pp (se 0.16), which 8 seeds do not settle.

**Used.** Learning rate ×1.5: +0.36 pp over 27 seeds (se 0.10) at no cost in time.

## Where to stop: epochs and width

<img src="figures/final_epochs.png" width="520" alt="Accuracy and time relative to 12 epochs">

| Against the final setting | Accuracy | Time |
|---|---|---|
| 10 epochs | −0.68 pp (10 seeds) | −4.9 s |
| 16 epochs | +0.84 pp (1 seed) | +12.3 s |
| 24 epochs | +1.44 pp (1 seed) | +31 s |
| Last block 768 wide | +0.39 pp (se 0.32) | +8.7 s |

The dashed line is the 9 s per pp from [the rules](#the-task-and-its-rules). Up to 12 epochs, one more pp costs about 7 s. After that it costs 15 s or more, and the accuracy stops near 78.6–78.9% even with 70 epochs. Without a time limit, a larger network with 48 epochs reached 79.75 ± 0.27% in 251 s.

<img src="figures/final_time.png" width="760" alt="The 30.1 seconds split into first layer, epochs 1 to 6, 7 to 11, epoch 12 with kNN, and prediction">

## What the final network learned

| | First layer | Block 1 | Block 2 | Block 3 |
|---|---|---|---|---|
| Accuracy of a linear classifier on the features | 11.8% | 21.6% | 44.4% | 71.4% |
| Effective number of PCA dimensions | 5.8 | 9.0 | 24.5 | 70.3 |

- The right class is among the top 5 for 94.6% of the images.
- 37.8% of the errors stay within the same superclass (4% by chance). People and similar trees are confused most.
- 64.0% of the validation images are right with all 8 seeds and 12.0% are wrong with all 8.

<img src="figures/errors_pairs.png" width="560" alt="Pairs of classes that are confused most often">

## What did not work

| Idea | Accuracy | Time |
|---|---|---|
| Training on the hardest 75% of the images | −0.56 | −4.9 s |
| Cosine classifier | −0.82 to −6.24 | none |
| MLP head | −2.17 | +0.3 s |
| Depthwise convolutions in all blocks | −2.7 to −3.0 | −6 to −7 s |
| No BatchNorm in the residual blocks | −3.79 | none |
| A second residual unit in block 3 | −1.54 | +5.1 s |
| Squeeze-and-excitation | +0.06 | +2.6 s |
| More test-time crops (zoom) | −0.5 to −1.5 | not used |
| `torch.compile` | same | recompiles for each image size: 178 s instead of 21 s |

Accuracy in pp. All of them, with their errors, are in the [experiment log](experiments/README.md).

## How far this was verified

About 2,000 recorded training runs: 1,570 in 75 Kaggle sweeps and 382 on Colab, all on a T4, plus the Colab experiments listed separately in the log.

**What was done**

- **Same seed, same session.** Differences are paired. The same seed gave up to 1 pp difference between sessions and times moved by 5–15%, so numbers from different sessions are never subtracted to judge a change.
- **New seeds before adopting.** Gains chosen on a few seeds shrink. The large early changes were accepted on 3 to 5 seeds; the small later ones had to show a mean of at least twice the standard error on new seeds.

| Change | First seen | New seeds |
|---|---|---|
| First kNN settings | +0.51 | +0.34 |
| Reflect padding (10 epochs) | +0.52 | +0.11 |
| Hub penalty in the kNN | +0.38 | +0.12 |

- **Stability.** 42 runs of the final version without a failed run. The version before it also survived learning rates ×1.5 and ×0.67 (3 seeds each).
- **Final numbers.** 77.42 ± 0.38% over 8 seeds, and 77.43 ± 0.29% over 30 new seeds in another session.
- **Test set.** No change was chosen by a test score. The private score, 77.09%, is 0.3 pp below the average validation accuracy of the recipe. Reusing the same 5,000 validation images for every choice makes a gap of that size plausible. It is one run, so this is not a precise estimate.

**What was not done**

- Experiments 1 and 2 were not repeated on the final network.
- Experiment 4 and the block-by-block numbers of experiment 3 were measured on Colab, not on Kaggle.
- The 16 and 24 epoch results are from one seed, and the width result is not significant.
- The numbers come from the course notebook on Kaggle. The scripts here contain the same model and training code in a new, smaller runner. With small random data on a CPU, the weights and predictions are bit-identical to the original code. **The scripts themselves have not been timed on a T4.**
- The course baseline is re-implemented here, not copied. Its network was checked the same way; its CPU image pipeline was not.

## Run it

Needs a CUDA GPU and PyTorch 2.4 or newer.

```bash
pip install -r requirements.txt
python train.py --seeds 0 1 2            # final recipe, downloads CIFAR-100 on the first run
python experiments/run.py experiments/configs/bw1.json   # one experiment
python results/summarize.py bw1 --fresh --against v4     # recorded results, no GPU needed
python tests/test_recipe.py              # checks on random images, CPU is enough
```

## Files

```
recipe.py         final model, training and prediction
benchmark.py      data split, seeds, timing
train.py          command line for the final recipe
config.json       final settings
experiments/      log of all experiments, their settings, and the code with every variant
results/          all recorded runs as CSV, and the script that prints means and paired differences
figures/          figures of this page
tests/            checks that run without a GPU
```

## Credits

- [AIDDA-Institute/CIFAR-100-speedrun](https://github.com/AIDDA-Institute/CIFAR-100-speedrun) (MIT), the "futurebiohackers" entry: residual blocks, growing image size, color changes and several optimizer constants.
- [KellerJordan/cifar10-airbench](https://github.com/KellerJordan/cifar10-airbench) (MIT): fixed whitening layer, Lookahead, BatchNorm-bias learning rate and the overall layout of the small CNN.

Their license texts are in [NOTICE](NOTICE). The code in this repository is under the [MIT license](LICENSE).
