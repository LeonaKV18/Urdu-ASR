# 06 mT5-small on all three transcripts

mT5-small (300 million parameters, all of them trained) reads the three transcripts, joined with " | ", and writes the corrected sentence. It reads text as word pieces. Clips as in [05](../05_tinyaya_three_recognisers/README.md).

It shows whether a small encoder-decoder combines the transcripts as well as Tiny-Aya.

## Files

| File | Contents |
|---|---|
| `mt5_three_recognisers.ipynb` | Trains, corrects, scores |
| `results/corrections/mt5_three_recognisers.csv` | One row per clip and condition: text, status, seconds, input and output tokens |
| `results/scores/mt5_three_recognisers_scores.csv` | WER, CER, S/D/I % for every set of clips |
| `results/scores/mt5_three_recognisers_vs_baseline.csv` | WER difference to each baseline with its paired-bootstrap 95% interval, lines changed, improved, worsened |
| `results/scores/mt5_three_recognisers_benchmark_two_references.csv` | The 175 news and podcast benchmark clips scored against both dataset texts |
| `results/run_info/mt5_three_recognisers.json` | Model, settings, package versions |
| `results/run_info/mt5_three_recognisers_training_log.csv` | Train and dev loss at every dev check |

## Machine

NVIDIA GeForce RTX 4080 (16 GB), Ubuntu 22.04.4 LTS.

## Results

Not run yet.
