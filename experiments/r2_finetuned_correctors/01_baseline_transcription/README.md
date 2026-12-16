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

Not run yet.
