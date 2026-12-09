# Round 2: fine-tuned correctors

Plan, nothing run yet.

Does a small fine-tuned corrector improve on the best recogniser, and does giving it three transcripts instead of one help? Tiny-Aya-Fire is fine-tuned with LoRA twice, once on the Indic transcript alone and once on all three, so the input is the only difference. A second small model (mT5 or ByT5) may be added.

## Data

UrduSpeech standard Urdu, all categories except poetry. Hours are computed from the audio files.

| Split | Taken from | Size | Reference |
|---|---|---|---|
| Train | 90% of cleaned corpus clips | about 37 h | Gemini-written |
| Dev (settings, when to stop) | the other 10% | about 4 h | Gemini-written |
| Test | all benchmark clips | 1,776 clips, 2.9 h | human-checked; also scored against the dataset's second text |

Train, dev and test use the same categories. Train and dev are split by (category, speaker label), seed 42. FLEURS test+val is an extra test set; FLEURS train is not used, because Omnilingual was trained on it.

Cleaning (train and dev only): drop empty or Latin-letter references, references under 3 words, under 1 or over 6 words per second, duplicates and overlaps with test references, and clips where all three recognisers are above 60% WER. Of 27,633 corpus clips (44.9 h), about 24,160 (41.1 h) pass the first four rules.

## Comparisons, on identical clips

Indic, ROVER and the trained voter on every test clip. Saved Gemma and Gemini results only on the 175 news + podcast benchmark clips and FLEURS test+val.

## Files

| Folder | Contents |
|---|---|
| [01_baseline_transcription](01_baseline_transcription/README.md) | Transcribes the round 2 clips with the three recognisers |

## Results

Not run yet.
