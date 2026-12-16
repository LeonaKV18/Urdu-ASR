# 04 Tiny-Aya-Fire on Indic

Tiny-Aya-Fire is fine-tuned with LoRA to turn the Indic Transcribe transcript into the reference. It trains on the round 2 train clips, with the LoRA settings and prompt of the released adapter. The dev clips decide when training stops.

It shows how much fine-tuning on our data improves the best recogniser.

## Files

| File | Contents |
|---|---|
| `tinyaya_indic.ipynb` | Trains, corrects, scores |
| `results/corrections/tinyaya_indic.csv` | One row per clip and condition: text, status, seconds, input and output tokens |
| `results/scores/tinyaya_indic_scores.csv` | WER, CER, S/D/I % for every set of clips |
| `results/scores/tinyaya_indic_vs_baseline.csv` | WER difference to each baseline with its paired-bootstrap 95% interval, lines changed, improved, worsened |
| `results/scores/tinyaya_indic_benchmark_two_references.csv` | The 175 news and podcast benchmark clips scored against both dataset texts |
| `results/run_info/tinyaya_indic.json` | Model, settings, package versions |
| `results/run_info/tinyaya_indic_training_log.csv` | Train and dev loss at every dev check |

## Machine

NVIDIA GeForce RTX 4080 (16 GB), Ubuntu 22.04.4 LTS.

## Results

Not run yet.
