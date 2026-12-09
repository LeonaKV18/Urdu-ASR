# Round 2 baseline transcription

Transcribes the round 2 UrduSpeech clips (all categories except poetry) with Whisper-large-v3 (language Urdu, greedy decoding, 30 s windows for longer clips), Omnilingual LLM 1B v2 (default pipeline, beam search of 5) and Indic Transcribe Core (language `ur`, one pass per clip). Audio is converted to 16 kHz mono once and read by all three; clips over 40 s are not used.

The 1,200 UrduSpeech news and podcast clips already transcribed on Kaggle (175 benchmark, 1,025 corpus) are reused, not transcribed again; 100 of them are transcribed again on this machine to measure how much the transcripts differ between the Kaggle run and this machine. Benchmark clips are the test set; corpus clips are cleaned and split into train and dev (see [round 2](../README.md)).

## Files

| File | Contents |
|---|---|
| `baseline_transcription.ipynb` | Builds the environments, chooses the clips, transcribes, merges |
| `transcribe.py` | Worker called by the notebook |
| `data/round2/samples.csv` | Every listed clip: split, category, speaker, duration, reference, reason if excluded |
| `data/round2/all_recognisers_by_clip.csv` | Clips with all three transcripts; `transcribed_on` says which run |
| `data/round2/wer_by_category.csv` | WER of each recogniser per split and category |
| `data/round2/check_vs_kaggle.csv` | The 100 clips transcribed on Kaggle and on this machine |

## Machine

NVIDIA GeForce RTX 4080 (16 GB), Ubuntu 22.04.4 LTS.

## Results

Not run yet.
