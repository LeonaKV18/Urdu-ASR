# 03 Fusion GEC

An LLM receives the Whisper, Omnilingual and Indic Transcribe transcripts of a clip together, with five examples, and writes one corrected line. Prompt `fusion_few_shot` in [PROMPTS.md](../../../PROMPTS.md).

The fused line is scored against each of the three baselines from [01](../01_baseline_transcription/README.md).

## What is run

| Notebook | LLM |
|---|---|
| `fusion_few_shot_gemma.ipynb` | Gemma-3-12B |
| `fusion_few_shot_gemini.ipynb` | Gemini |

## Files

| File | Contents |
|---|---|
| `results/corrections/<notebook>.csv` | One row per clip and condition: corrected text, status, LLM seconds, calls, input and output tokens |
| `results/scores/<notebook>_scores.csv` | WER, CER, S/D/I %, recogniser and LLM minutes, calls and tokens, for every subset, on all clips and on references with 3+ words, for the baseline and the corrected transcripts |
| `results/scores/<notebook>_vs_baseline.csv` | WER difference to each baseline recogniser with its paired-bootstrap 95% interval, lines changed, lines improved, lines worsened |
| `results/run_info/<notebook>.json` | LLM, settings, package versions, example clip IDs, LLM minutes |

## Machine

NVIDIA GeForce RTX 4080 (16 GB), Intel i9-13900K, 62 GiB RAM, Ubuntu 22.04.4 LTS.

## Results

WER %. Columns: 251, 175 and 1,025 clips. Benchmark references are human-checked; corpus references are Gemini-written. Intervals are in `results/scores/`.

| System | FLEURS test+val | UrduSpeech benchmark | UrduSpeech corpus |
|---|---|---|---|
| Indic, no correction | 12.57 | 7.51 | 9.71 |
| Gemma five-shot fusion | 12.95 | 8.96 | 12.24 |
| Gemini five-shot fusion | 11.28 | 6.18 | 8.50 |

## What it shows

Gemini fusion has the lowest WER on all three sets; Gemma fusion does not improve on Indic. One corpus clip (1-word reference, 256 words from Indic) inflates Indic's corpus WER: without it the corpus gain of Gemini fusion is 0.75 points, not 1.21.
