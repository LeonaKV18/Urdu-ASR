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

RTX 4080, `LIMIT = None`. Trained on 17,982 train clips with 2,018 dev clips for 18.6 minutes: 16 dev checks. The stop counter was reached at the last check, after all 5,620 planned updates. Best dev loss 0.4857 at update 4,500. Micro-batch 4 with 4 accumulation steps (16 clips per update). Correcting 2,027 clips (1,776 benchmark, 251 FLEURS) took 0.4 minutes: 2,021 outputs are `ok`, 6 are `cut_off`, 0 are empty.

**WER %** (Indic Transcribe Core alone, mT5-small (fine-tuned), and the 95% paired-bootstrap interval of the difference)

| Clips | Number | Indic Transcribe Core alone | mT5-small (fine-tuned) | Difference (95% interval) |
|---|---|---|---|---|
| UrduSpeech benchmark, all | 1,776 | 11.63 | 11.64 | +0.01 [-0.26, +0.27] |
| UrduSpeech benchmark, news + podcast | 175 | 7.51 | 7.96 | +0.45 [-0.67, +1.74] |
| FLEURS test + validation | 251 | 12.57 | 12.66 | +0.09 [-0.22, +0.39] |

The intervals for every pair are in `mt5_three_recognisers_vs_baseline.csv`.
