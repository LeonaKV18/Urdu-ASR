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

RTX 4080, `LIMIT = None`. Trained on 17,982 train clips with 2,018 dev clips for 45.9 minutes: 10 dev checks. It completed all 2,248 of 2,248 planned updates and did not stop early. Best dev loss 0.3843 at update 2,248. Correcting 2,027 clips (1,776 benchmark, 251 FLEURS) took 3.9 minutes: 2,022 outputs are `ok`, 5 are `cut_off`, 0 are empty.

**WER %** (Indic Transcribe Core alone, Tiny-Aya-Fire (fine-tuned), and the 95% paired-bootstrap interval of the difference)

| Clips | Number | Indic Transcribe Core alone | Tiny-Aya-Fire (fine-tuned) | Difference (95% interval) |
|---|---|---|---|---|
| UrduSpeech benchmark, all | 1,776 | 11.63 | 11.33 | -0.30 [-0.53, -0.05] |
| UrduSpeech benchmark, news + podcast | 175 | 7.51 | 7.07 | -0.44 [-1.33, +0.54] |
| FLEURS test + validation | 251 | 12.57 | 11.56 | -1.01 [-1.54, -0.54] |

The intervals for every pair are in `tinyaya_three_recognisers_vs_baseline.csv`.
