# 03 Trained voter

A gradient-boosted tree classifier (scikit-learn, 300 trees) is trained on the round 2 train clips to pick the word wherever the three transcripts differ. It uses which recogniser wrote each candidate, how common the word is in the training references, its neighbouring words and its spelling distance to the other candidates. A second condition takes the Omnilingual transcript when Indic writes far more words than both others.

It is the baseline for fusion: the gain from a learned word vote.

## Files

| File | Contents |
|---|---|
| `trained_voter.ipynb` | Trains, votes, scores |
| `results/corrections/trained_voter.csv` | One row per clip and condition: text, status, seconds, input and output tokens |
| `results/scores/trained_voter_scores.csv` | WER, CER, S/D/I % for every set of clips |
| `results/scores/trained_voter_vs_baseline.csv` | WER difference to each baseline with its paired-bootstrap 95% interval, lines changed, improved, worsened |
| `results/scores/trained_voter_benchmark_two_references.csv` | The 175 news and podcast benchmark clips scored against both dataset texts |
| `results/run_info/trained_voter.json` | Model, settings, package versions |

## Machine

Intel i9-13900K, 62 GiB RAM, Ubuntu 22.04.4 LTS. Runs on the CPU.

## Results

Runs on the CPU, `LIMIT = None`. The classifier was trained on 17,982 train clips (289,409 word rows) in 0.6 minutes; all 300 trees were kept (no early stopping). Three conditions on 4,045 clips (1,776 benchmark, 2,018 dev, 251 FLEURS): all 12,135 outputs are `ok`; one dev clip, where Indic Transcribe's transcript is empty, has an empty text in each condition. The loop guard caught 22 clips.

**WER %** (Indic Transcribe Core alone, trained voter, and the 95% paired-bootstrap interval of the difference)

| Clips | Number | Indic Transcribe Core alone | Trained voter | Difference (95% interval) |
|---|---|---|---|---|
| UrduSpeech benchmark, all | 1,776 | 11.63 | 10.73 | -0.90 [-2.39, -0.11] |
| UrduSpeech benchmark, news + podcast | 175 | 7.51 | 6.89 | -0.62 [-0.96, -0.34] |
| FLEURS test + validation | 251 | 12.57 | 12.43 | -0.15 [-0.34, +0.03] |

Trained voter with the loop guard has the same WER on all three sets: 10.73, 6.89 and 12.43. Indic Transcribe Core with the loop guard only: 10.92, 7.51 and 12.57. The intervals for every pair are in `trained_voter_vs_baseline.csv`.
