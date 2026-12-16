# 07 ByT5-small on all three transcripts

ByT5-small reads the three transcripts as raw bytes (two per Urdu letter) and writes the corrected sentence. Input and clips as in [06](../06_mt5_three_recognisers/README.md).

It shows whether reading bytes fixes more spelling errors than reading word pieces.

## Files

| File | Contents |
|---|---|
| `byt5_three_recognisers.ipynb` | Trains, corrects, scores |
| `results/corrections/byt5_three_recognisers.csv` | One row per clip and condition: text, status, seconds, input and output tokens |
| `results/scores/byt5_three_recognisers_scores.csv` | WER, CER, S/D/I % for every set of clips |
| `results/scores/byt5_three_recognisers_vs_baseline.csv` | WER difference to each baseline with its paired-bootstrap 95% interval, lines changed, improved, worsened |
| `results/scores/byt5_three_recognisers_benchmark_two_references.csv` | The 175 news and podcast benchmark clips scored against both dataset texts |
| `results/run_info/byt5_three_recognisers.json` | Model, settings, package versions |
| `results/run_info/byt5_three_recognisers_training_log.csv` | Train and dev loss at every dev check |

## Machine

NVIDIA GeForce RTX 4080 (16 GB), Ubuntu 22.04.4 LTS.

## Results

Not run yet.
