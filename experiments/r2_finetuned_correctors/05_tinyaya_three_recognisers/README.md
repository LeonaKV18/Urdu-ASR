# 05 Tiny-Aya-Fire on all three transcripts

The same model, settings and clips as [04](../04_tinyaya_indic/README.md), with the Indic Transcribe, Omnilingual and Whisper transcripts as input.

The difference to 04 is what fusion adds.

## Files

| File | Contents |
|---|---|
| `tinyaya_three_recognisers.ipynb` | Trains, corrects, scores |
| `results/corrections/tinyaya_three_recognisers.csv` | One row per clip and condition: text, status, seconds, input and output tokens |
| `results/scores/tinyaya_three_recognisers_scores.csv` | WER, CER, S/D/I % for every set of clips |
| `results/scores/tinyaya_three_recognisers_vs_baseline.csv` | WER difference to each baseline with its paired-bootstrap 95% interval, lines changed, improved, worsened |
| `results/scores/tinyaya_three_recognisers_benchmark_two_references.csv` | The 175 news and podcast benchmark clips scored against both dataset texts |
| `results/run_info/tinyaya_three_recognisers.json` | Model, settings, package versions |
| `results/run_info/tinyaya_three_recognisers_training_log.csv` | Train and dev loss at every dev check |

## Machine

NVIDIA GeForce RTX 4080 (16 GB), Ubuntu 22.04.4 LTS.

## Results

Not run yet.
