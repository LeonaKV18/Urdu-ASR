# Round 2: fine-tuned correctors

Small correctors are fine-tuned on our recognisers' transcripts of UrduSpeech. Round 2 measures how much fine-tuning improves on the recognisers, how much more it gains from reading all three transcripts, and whether correction still helps the stronger recognisers.

## What is run

| Experiment | Role | Input |
|---|---|---|
| [01 Baseline transcription](01_baseline_transcription/README.md) | The three recognisers alone | audio |
| [02 Released correctors](02_released_correctors/README.md) | Baseline | one transcript |
| [03 Trained voter](03_trained_voter/README.md) | Baseline for fusion | all three |
| [04 Tiny-Aya-Fire](04_tinyaya_indic/README.md) | Fine-tuning | Indic |
| [05 Tiny-Aya-Fire](05_tinyaya_three_recognisers/README.md) | Fine-tuning with fusion | all three |
| [06 mT5-small](06_mt5_three_recognisers/README.md) | Another fusion model | all three |
| [07 ByT5-small](07_byt5_three_recognisers/README.md) | Another fusion model | all three |

`compare.py` puts every system side by side with the round 1 results and writes `results/comparison.csv`.

## Data

UrduSpeech standard Urdu, all categories except poetry.

| Split | Taken from | Size | Reference |
|---|---|---|---|
| Train | 90% of cleaned corpus clips | about 37 h | Gemini-written |
| Dev | the other 10% | about 4 h | Gemini-written |
| Test | all benchmark clips | 1,776 clips, 2.9 h | human-checked |
| Test | FLEURS test and validation | 251 clips | human-written |

Train and dev are split by category and speaker label (seed 42). From train and dev, cleaning removes empty or Latin-letter references, references under 3 words, clips under 1 or over 6 words per second, duplicates, overlaps with test references, and clips where all three recognisers are above 60% WER.

## Results

WER %, with the difference to the recogniser that supplies the input and its 95% bootstrap interval over groups of related clips (negative is lower). Experiments 03 to 07 correct Indic Transcribe Core, or all three transcripts, and are compared with Indic Transcribe Core alone.

| System | Benchmark, all (1,776) | Difference to its recogniser alone | News + podcast (175) | FLEURS (251) |
|---|---|---|---|---|
| Whisper-large-v3 alone | 22.47 |  | 16.38 | 20.64 |
| Omnilingual LLM 1B v2 alone | 19.86 |  | 15.12 | 15.24 |
| Indic Transcribe Core alone | 11.63 |  | 7.51 | 12.57 |
| 02 Released Qwen3-4B on Indic | 13.06 | +1.44 [+1.05, +1.78] | 8.71 | 14.19 |
| 02 Released Tiny-Aya-Fire on Indic | 12.86 | +1.23 [+0.93, +1.45] | 8.36 | 13.34 |
| 03 Trained voter | 10.73 | -0.90 [-2.80, -0.07] | 6.89 | 12.43 |
| 04 Tiny-Aya-Fire on Indic | 11.78 | +0.16 [-0.06, +0.32] | 7.53 | 12.91 |
| 05 Tiny-Aya-Fire on all three | 11.33 | -0.30 [-0.58, -0.07] | 7.07 | 11.56 |
| 06 mT5-small on all three | 11.64 | +0.01 [-0.22, +0.28] | 7.96 | 12.66 |
| 07 ByT5-small on all three | 12.46 | +0.83 [+0.06, +2.08] | 10.78 | 12.44 |

The released correctors on Whisper-large-v3 and Omnilingual LLM 1B v2, the CER, the 1,025 round 1 corpus clips, the round 1 systems, and the differences between our systems are in `results/comparison.csv`.
