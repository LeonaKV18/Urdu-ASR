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

RTX 4080, `LIMIT = None`. Trained on 17,982 train clips with 2,018 dev clips for 65.5 minutes: 9 dev checks. It stopped early at update 3,372 of 5,620 planned. Best dev loss 0.0965 at update 2,248. Correcting 2,027 clips (1,776 benchmark, 251 FLEURS) took 3.5 minutes: 2,015 outputs are `ok`, 12 are `cut_off`, 0 are empty.

**WER %** (Indic Transcribe Core alone, ByT5-small (fine-tuned), and the 95% paired-bootstrap interval of the difference)

| Clips | Number | Indic Transcribe Core alone | ByT5-small (fine-tuned) | Difference (95% interval) |
|---|---|---|---|---|
| UrduSpeech benchmark, all | 1,776 | 11.63 | 12.46 | +0.83 [+0.11, +1.70] |
| UrduSpeech benchmark, news + podcast | 175 | 7.51 | 10.78 | +3.27 [-0.23, +8.04] |
| FLEURS test + validation | 251 | 12.57 | 12.44 | -0.13 [-0.41, +0.15] |

The intervals for every pair are in `byt5_three_recognisers_vs_baseline.csv`.
