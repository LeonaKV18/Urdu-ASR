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

RTX 4080, `LIMIT = None`. Trained on 17,982 train clips with 2,018 dev clips for 29.1 minutes: 10 dev checks. It completed all 2,248 of 2,248 planned updates and did not stop early. Best dev loss 0.4698 at update 2,248. Correcting 2,027 clips (1,776 benchmark, 251 FLEURS) took 3.3 minutes: 2,025 outputs are `ok`, 2 are `cut_off`, 0 are empty.

**WER %** (Indic Transcribe Core alone, Tiny-Aya-Fire (fine-tuned), and the 95% paired-bootstrap interval of the difference)

| Clips | Number | Indic Transcribe Core alone | Tiny-Aya-Fire (fine-tuned) | Difference (95% interval) |
|---|---|---|---|---|
| UrduSpeech benchmark, all | 1,776 | 11.63 | 11.78 | +0.16 [+0.01, +0.32] |
| UrduSpeech benchmark, news + podcast | 175 | 7.51 | 7.53 | +0.02 [-0.48, +0.49] |
| FLEURS test + validation | 251 | 12.57 | 12.91 | +0.34 [-0.01, +0.69] |

The intervals for every pair are in `tinyaya_indic_vs_baseline.csv`.
