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

Not run yet.
