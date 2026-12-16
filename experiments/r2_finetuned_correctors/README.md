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

Not run yet.
