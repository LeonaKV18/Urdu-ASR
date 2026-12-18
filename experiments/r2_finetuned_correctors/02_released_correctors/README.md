# 02 Released correctors

Haider et al.'s Qwen3-4B and Tiny-Aya-Fire LoRA adapters correct the Whisper-large-v3, Omnilingual and Indic Transcribe transcripts, one transcript at a time. The prompt is sent in chat format, and the first line of the output is used. Clips: the 1,776 UrduSpeech benchmark clips, 251 FLEURS test and validation clips, and 1,025 UrduSpeech corpus clips from round 1.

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

RTX 4080. Chat format, `LIMIT = None`: 3,052 clips with 6 conditions, 18,312 outputs, no errors. 9,134 Qwen3-4B and 9,122 Tiny-Aya-Fire outputs are `ok`, 22 and 34 are `cut_off`, none are `empty_output`.

**WER %** (recogniser alone, with Qwen3-4B adapter, with Tiny-Aya-Fire adapter)

| Clips | Number | Recogniser | Alone | + Qwen3-4B | + Tiny-Aya-Fire |
|---|---|---|---|---|---|
| UrduSpeech benchmark, news + podcast | 175 | Indic Transcribe Core | **7.51** | 8.71 | 8.36 |
| | | Omnilingual LLM 1B v2 | 15.12 | 15.63 | **14.29** |
| | | Whisper-large-v3 | 16.38 | 16.42 | **14.51** |
| FLEURS test + validation | 251 | Indic Transcribe Core | **12.57** | 14.19 | 13.34 |
| | | Omnilingual LLM 1B v2 | 15.24 | 16.01 | **15.11** |
| | | Whisper-large-v3 | 20.64 | 21.23 | **19.67** |
| UrduSpeech benchmark, all | 1,776 | Indic Transcribe Core | **11.63** | 13.06 | 12.86 |
| | | Omnilingual LLM 1B v2 | 19.86 | 19.77 | **19.07** |
| | | Whisper-large-v3 | **22.47** | 22.81 | 22.64 |
| UrduSpeech corpus (round 1 clips) | 1,025 | Indic Transcribe Core | **9.71** | 11.27 | 10.41 |
| | | Omnilingual LLM 1B v2 | **14.76** | 15.88 | 15.31 |
| | | Whisper-large-v3 | 22.90 | 22.49 | **21.52** |

Both correctors made Indic Transcribe's WER higher on every set. Tiny-Aya-Fire lowered Whisper-large-v3's WER on three of the four sets, with a 95% interval that excludes 0 (not on the full benchmark). The intervals for every pair are in `released_correctors_vs_baseline.csv`.
