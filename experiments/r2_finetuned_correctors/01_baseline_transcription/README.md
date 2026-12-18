# 01 Round 2 baseline transcription

Transcribes the round 2 UrduSpeech clips (all categories except poetry, up to 40 s) with Whisper-large-v3 (language Urdu, greedy decoding, 30 s windows for longer clips), Omnilingual LLM 1B v2 (default pipeline, beam search of 5) and Indic Transcribe Core (language `ur`, one pass per clip), from the same 16 kHz mono audio.

The 1,200 news and podcast clips transcribed on Kaggle are reused, and 100 of them are transcribed again to measure the difference between the two machines. Benchmark clips are the test set; corpus clips are cleaned and split into train and dev.

## Files

| File | Contents |
|---|---|
| `baseline_transcription.ipynb` | Builds the environments, chooses the clips, transcribes, merges |
| `transcribe.py` | Worker called by the notebook |
| `data/round2/samples.csv` | Every listed clip: split, category, speaker, duration, reference, reason if excluded |
| `data/round2/all_recognisers_by_clip.csv` | Clips with all three transcripts and the run that made them |
| `data/round2/wer_by_category.csv` | WER of each recogniser per split and category |
| `data/round2/check_vs_kaggle.csv` | The 100 clips transcribed on both machines |

## Machine

NVIDIA GeForce RTX 4080 (16 GB), Ubuntu 22.04.4 LTS.

## Results

RTX 4080. 24,955 clips were transcribed by all three recognisers: 23,861 here and 1,094 reused from the round 1 Kaggle run. From these, 3,179 train and dev clips on which all three recognisers have a WER above 60% are left out, which leaves 21,776 clips: 17,982 train (33.3 h, 1,250 speakers), 2,018 dev (4.0 h, 287 speakers) and 1,776 test (2.9 h, 42 speakers). No speaker is in both test and train or dev. Of the 21,776 clips, 20,734 were transcribed here and 1,042 come from the Kaggle run.

**WER % (CER % in brackets)**

| Clips | Number | Whisper-large-v3 | Omnilingual LLM 1B v2 | Indic Transcribe Core |
|---|---|---|---|---|
| UrduSpeech benchmark (test) | 1,776 | 22.47 (13.03) | 19.86 (11.24) | **11.63 (6.73)** |
| UrduSpeech dev | 2,018 | 26.68 | 21.14 | **11.70** |
| UrduSpeech train | 17,982 | 25.20 | 21.13 | **12.18** |
| FLEURS test + validation (transcribed in round 1) | 251 | 20.64 (7.41) | 15.24 (5.08) | **12.57 (4.71)** |

- **Time on this machine:** 0.42 s per clip for Whisper-large-v3 (145 min), 0.61 s for Omnilingual LLM 1B v2 (211 min) and 0.18 s for Indic Transcribe Core (62 min), over the 20,734 clips transcribed here.
- **Check against the Kaggle run:** 100 clips were transcribed on both machines. Omnilingual gave identical text on all 100; Whisper and Indic Transcribe on 94. The words that differ are 0.51% for Whisper and 0.35% for Indic Transcribe. WER on these clips, Kaggle against this machine: Whisper 21.37 and 21.31, Omnilingual 15.92 and 15.92, Indic Transcribe 9.62 and 9.46.
- **Status:** 138 Whisper transcripts are marked `cut_off` and 1 Indic Transcribe transcript is `empty_output`; all other transcripts are `ok`.
