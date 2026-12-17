# 02 Released correctors

Haider et al.'s Qwen3-4B and Tiny-Aya-Fire LoRA adapters correct the Whisper-large-v3, Omnilingual and Indic Transcribe transcripts, one transcript at a time. Only the first line of a model's output is used; Qwen3-4B's line is also cut where it is closest to the input transcript, because it does not stop after the correction. Clips: the 1,776 UrduSpeech benchmark clips, 251 FLEURS test and validation clips, and 1,025 UrduSpeech corpus clips from round 1.

It shows how much an already trained Urdu corrector helps each recogniser.

## Files

| File | Contents |
|---|---|
| `released_correctors.ipynb` | Corrects, scores |
| `results/corrections/released_correctors.csv` | One row per clip and condition: text, status, seconds, input and output tokens, full model output |
| `results/scores/released_correctors_scores.csv` | WER, CER, S/D/I % for every set of clips |
| `results/scores/released_correctors_vs_baseline.csv` | WER difference to each baseline with its paired-bootstrap 95% interval, lines changed, improved, worsened |
| `results/scores/released_correctors_benchmark_two_references.csv` | The 175 news and podcast benchmark clips scored against both dataset texts |
| `results/run_info/released_correctors.json` | Model, settings, package versions |

## Machine

NVIDIA GeForce RTX 4080 (16 GB), Ubuntu 22.04.4 LTS.

## Results

Not run yet.
