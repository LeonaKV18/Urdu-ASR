# 08 Released Urdu correctors

Haider et al. (2026) fine-tuned Qwen3-4B and Tiny-Aya-Fire on Whisper-large-v3-turbo transcripts with Gemini-written targets, and released both LoRA adapters (CC BY-NC 4.0). Here they correct the transcripts of our three recognisers, with no training by us. Each output is compared with the recogniser's own transcript and with Gemma few-shot correction of the same transcript from [02](../02_gec_single_recogniser/README.md).

It shows whether a corrector trained by someone else, on other audio, helps on our clips.

## Files

| File | Contents |
|---|---|
| `released_correctors.ipynb` | Corrects, scores |
| `results/corrections/released_correctors.csv` | One row per clip and condition: corrected text, status, LLM seconds, input and output tokens |
| `results/scores/released_correctors_scores.csv` | WER, CER, S/D/I %, recogniser and LLM minutes, tokens, for every subset |
| `results/scores/released_correctors_vs_baseline.csv` | WER difference to the recogniser and to Gemma few-shot with its paired-bootstrap 95% interval (clip and group), lines changed, improved, worsened |
| `results/scores/released_correctors_benchmark_two_references.csv` | The 175 benchmark clips scored against both dataset texts |
| `results/run_info/released_correctors.json` | Models and revisions, settings, package versions |

## Machine

NVIDIA GeForce RTX 4080 (16 GB), Ubuntu 22.04.4 LTS.

## Results

Not run yet.
