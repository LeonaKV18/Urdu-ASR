# 07 YouTube spot check

The three recognisers on 30 Urdu YouTube Shorts with human reference transcripts (Awaaz se Alfaaz evaluation set). No correction or fusion. `youtube_spot_check.ipynb` transcribes and scores; `youtube_spot_check_v2.ipynb` also scores with numbers written as words.

## Results

| System | WER % | CER % |
|---|---|---|
| Indic Transcribe Core | **13.20** | 5.19 |
| Omnilingual LLM 1B v2 | 17.95 | 8.51 |
| The dataset's own system | 21.55 | 11.15 |
| Whisper-large-v3 | 27.52 | 16.20 |

30 videos, 8,278 reference words. The recognisers rank as on the other datasets.
