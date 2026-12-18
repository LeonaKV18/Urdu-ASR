"""Round 2 transcription worker. Called by transcription.ipynb.

    python transcribe.py prepare
    python transcribe.py whisper|omnilingual|indic  check|benchmark|corpus
    python transcribe.py merge

Whisper: greedy, language Urdu. Omnilingual: pipeline defaults. Indic: language ur, one pass. Audio: 16 kHz mono float WAV.
Optional environment variables: R2_DATA, R2_AUDIO, R2_LIMIT (clips per source, for a short test),
R2_CHECK (clips re-transcribed to compare machines), R2_WHISPER (model name, for a short test).
"""
import os, re, sys, json, time, string, tempfile, unicodedata
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "data" / "transcripts").is_dir())
OLD = ROOT / "data" / "transcripts"
DATA = Path(os.environ.get("R2_DATA") or ROOT / "data" / "round2")
AUDIO = Path(os.environ.get("R2_AUDIO") or Path.home() / "urdu_asr" / "audio16k")
LIMIT = int(os.environ.get("R2_LIMIT") or 0)
CHECK = int(os.environ.get("R2_CHECK") or 100)

REPO = "ASLP-lab/UrduSpeech"
SOURCES = {"benchmark": "benchmark/US-benchmark-Std/", "corpus": "corpus/US-Std/"}
SAMPLE_RATE = 16000
MAX_CLIP_SECONDS = 40
CHECKPOINT_EVERY = 50
SEED = 42
DEV_SHARE = 0.10
RECOGNISERS = {"whisper": "whisper_large_v3", "omnilingual": "omnilingual_llm_1b_v2", "indic": "indic_transcribe_core"}
COLUMNS = ["clip_id", "transcript", "time_s", "status", "decoding", "word_confidence"]
CATEGORY_ALIASES = {"interviews": "interview", "youtubereviews": "youtubereview", "vlog": "vlogs",
                    "roadside": "roadsideinterview"}

# clean_urdu v1
_DIAC_RE = re.compile("[ؐ-ؚـً-ٰۖ-ۜ۟-۪ۨ-ۭ]")
_PUNCT = set(string.punctuation) | set("۔،؟؛٪।॥“”"
                                       "‘’—–…«»‖‐‒·")
_IZAFAT = {"اے", "ای", "ئے", "ء", "ے", "او"}
_UMAP = {"ي": "ی", "ك": "ک", "ة": "ہ", "ۃ": "ہ",
         "ى": "ی", "إ": "ا", "أ": "ا", "آ": "ا",
         "ٲ": "ا", "ٳ": "ا", "ؤ": "و", "ئ": "ی"}


def clean_urdu(text):
    t = unicodedata.normalize("NFC", str(text))
    t = _DIAC_RE.sub("", t)
    t = "".join(_UMAP.get(ch, ch) for ch in t)
    t = "".join(" " if ch in _PUNCT else ch for ch in t)
    return " ".join(w for w in t.split() if w not in _IZAFAT).strip()


def read_csv(path):
    return pd.read_csv(path, keep_default_na=False)


def audio_path(clip_id):
    return AUDIO / (clip_id.replace("/", "__") + ".wav")


# ---------------------------------------------------------------- prepare

def retry(fn, *args, **kw):
    for attempt in range(10):
        try:
            return fn(*args, **kw)
        except Exception as e:
            if attempt == 9:
                raise
            wait = 30 * (attempt + 1) if "429" in str(e) else 5 * (attempt + 1)
            print(f"  download failed ({type(e).__name__}), retrying in {wait} s", flush=True)
            time.sleep(wait)


def read_text(path):
    """Plain download. hf_hub_download returned the same file for the folders PODCAST/ and Podcast/, which both exist."""
    import urllib.request, urllib.parse
    from huggingface_hub import get_token
    headers = {"Authorization": f"Bearer {get_token()}"} if get_token() else {}
    url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{urllib.parse.quote(path)}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120).read().decode("utf-8-sig")


def list_clips():
    from huggingface_hub import list_repo_files
    files = retry(list_repo_files, REPO, repo_type="dataset")
    wavs = {}
    for f in files:
        if f.lower().endswith(".wav"):
            wavs.setdefault(f.rsplit("/audio/", 1)[0].lower(), {})[f.rsplit("/", 1)[-1].lower()] = f
    rows, seen = [], set()
    for source, root in SOURCES.items():
        for jf in files:
            if not (jf.startswith(root) and jf.endswith(".jsonl") and "paralinguistic" not in jf.lower()):
                continue
            folder = jf.rsplit("/", 1)[0]
            category = re.sub("[^a-z]", "", folder.rsplit("/", 1)[-1].lower())
            category = CATEGORY_ALIASES.get(category, category)
            if category == "poetry":
                continue
            for line in retry(read_text, jf).splitlines():
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                name = (e.get("Audio_Clip") or e.get("audio_id") or "").rsplit("/", 1)[-1].lower()
                wav = wavs.get(folder.lower(), {}).get(name)
                if wav is None:
                    continue
                clip_id = "urduspeech/" + wav.rsplit(".", 1)[0]
                text = str(e.get("ground_truth") or e.get("Transcription") or "").strip()
                if clip_id in seen or (source == "benchmark" and not text):
                    continue
                seen.add(clip_id)
                rows.append({"clip_id": clip_id, "repo_path": wav, "source": source, "category": category,
                             "speaker": str(e.get("Speaker_id", "")), "reference": text,
                             "second_reference": str(e.get("Transcription") or "") if source == "benchmark" else ""})
    return pd.DataFrame(rows)


def runs(text, n=8):
    w = clean_urdu(text).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def text_rules(clips):
    """Cleaning rules 1, 2 and 4, on corpus clips only. Test clips are never dropped."""
    by_clip = read_csv(OLD / "all_recognisers_by_clip.csv")
    fleurs_test = by_clip[by_clip.dataset.eq("FLEURS") & by_clip.subset.isin(["test", "validation"])].reference
    test_runs = set().union(*map(runs, list(clips[clips.source == "benchmark"].reference) + list(fleurs_test)))
    test_texts = {clean_urdu(t) for t in clips[clips.source == "benchmark"].reference}
    reasons, seen = [], set()
    for source, text in zip(clips.source, clips.reference):
        clean = clean_urdu(text)
        why = ""
        if source == "corpus":
            if not clean or re.search("[A-Za-z]", text):
                why = "empty or Latin letters"
            elif len(clean.split()) < 3:
                why = "fewer than 3 words"
            elif clean in seen:
                why = "duplicate reference"
            elif clean in test_texts or runs(text) & test_runs:
                why = "overlaps a test reference"
            seen.add(clean)
        reasons.append(why)
    return reasons


def fetch(row):
    """Download one clip, save it as 16 kHz mono float WAV, return its duration."""
    import soundfile as sf, librosa
    from huggingface_hub import hf_hub_download
    path = audio_path(row.clip_id)
    if not path.exists():
        with tempfile.TemporaryDirectory() as tmp:
            raw = retry(hf_hub_download, REPO, row.repo_path, repo_type="dataset", local_dir=tmp)
            audio, sr = sf.read(raw, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SAMPLE_RATE:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
        part = path.with_suffix(".part")
        sf.write(part, audio, SAMPLE_RATE, subtype="FLOAT", format="WAV")
        part.replace(path)
    return row.clip_id, round(sf.info(str(path)).duration, 2)


def assign_splits(clips):
    """Test = benchmark. Corpus: whole (category, speaker) groups go to dev until about 10% of each category's audio."""
    clips["split"] = "train"
    clips.loc[clips.source == "benchmark", "split"] = "test"
    clips.loc[clips.excluded_reason != "", "split"] = "excluded"
    train = clips[clips.split == "train"]
    for category, part in train.groupby("category", sort=True):
        seconds = part.groupby("speaker").duration_s.sum().sort_index().sample(frac=1, random_state=SEED)
        target, got, dev = DEV_SHARE * seconds.sum(), 0.0, []
        for speaker, s in seconds.items():
            if got + s <= 1.1 * target:
                dev.append(speaker)
                got += s
        clips.loc[(clips.split == "train") & (clips.category == category) & clips.speaker.isin(dev), "split"] = "dev"
    return clips


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    AUDIO.mkdir(parents=True, exist_ok=True)
    clips = list_clips()
    clips["excluded_reason"] = text_rules(clips)
    old = read_csv(OLD / "all_recognisers_by_clip.csv")
    old = old[old.dataset == "UrduSpeech"]
    done = dict(zip(old.clip_id, old.duration_s.astype(float)))
    if LIMIT:
        pick = [clips[(clips.source == s) & ~clips.clip_id.isin(done) & (clips.excluded_reason == "")]
                .sample(LIMIT, random_state=SEED) for s in SOURCES]
        pick.append(clips[clips.clip_id.isin(done)].sample(LIMIT, random_state=SEED))
        clips = pd.concat(pick).sort_index()
    clips["already_transcribed"] = clips.clip_id.isin(done)
    reused = clips[clips.already_transcribed]
    check = reused.sample(min(CHECK, len(reused)), random_state=SEED).clip_id
    pd.DataFrame({"clip_id": check}).to_csv(DATA / "check_clips.csv", index=False)

    need = clips[(~clips.already_transcribed & (clips.excluded_reason == "")) | clips.clip_id.isin(check)]
    print(f"{len(clips)} clips listed; {int(clips.already_transcribed.sum())} already transcribed; "
          f"{len(need)} audio files needed", flush=True)
    durations = dict(done)
    with ThreadPoolExecutor(8) as pool:
        for k, (clip_id, seconds) in enumerate(pool.map(fetch, need.itertuples()), 1):
            durations[clip_id] = seconds
            if k % 500 == 0 or k == len(need):
                print(f"  audio {k}/{len(need)}", flush=True)
    clips["duration_s"] = clips.clip_id.map(durations)

    kept = (clips.source == "corpus") & (clips.excluded_reason == "")
    words = clips.reference.map(lambda t: len(clean_urdu(t).split()))
    rate = words / clips.duration_s
    clips.loc[kept & ((rate < 1) | (rate > 6)), "excluded_reason"] = "under 1 or over 6 words per second"
    clips.loc[(clips.duration_s > MAX_CLIP_SECONDS) & (clips.excluded_reason == ""), "excluded_reason"] = \
        f"longer than {MAX_CLIP_SECONDS} s"
    clips = assign_splits(clips)
    clips.to_csv(DATA / "samples.csv", index=False, encoding="utf-8")
    summary = clips.groupby("split").agg(clips=("clip_id", "size"), hours=("duration_s", lambda s: s.sum() / 3600),
                                         already_transcribed=("already_transcribed", "sum"))
    print(summary.round(2).to_string())
    print("\nExcluded corpus clips by rule:")
    print(clips[clips.excluded_reason != ""].excluded_reason.value_counts().to_string())


# ---------------------------------------------------------------- transcribe

def todo_and_output(stem, stage):
    samples = read_csv(DATA / "samples.csv")
    if stage == "check":
        want = samples[samples.clip_id.isin(read_csv(DATA / "check_clips.csv").clip_id)]
        out = DATA / "check" / f"{stem}_transcripts.csv"
    else:
        splits = ["test"] if stage == "benchmark" else ["dev", "train"]
        want = samples[samples.split.isin(splits) & (samples.already_transcribed.astype(str) != "True")]
        want = want.sort_values("split", kind="stable")
        out = DATA / "transcripts" / f"{stem}_transcripts.csv"
    done = set()
    if out.exists():
        saved = read_csv(out)
        ok = saved[~saved.status.astype(str).str.startswith("error")]     # failed clips are tried again
        if len(ok) < len(saved):
            ok.to_csv(out, index=False, encoding="utf-8")
        done = set(ok.clip_id)
    return want[~want.clip_id.isin(done)], out


def run_recogniser(stem, stage, load):
    todo, out = todo_and_output(stem, stage)
    print(f"{stem} | {stage}: {len(todo)} clips to transcribe", flush=True)
    if not len(todo):
        return
    transcribe_one = load()
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, start = [], time.perf_counter()
    for k, clip in enumerate(todo.itertuples(), 1):
        t0 = time.perf_counter()
        try:
            r = transcribe_one(str(audio_path(clip.clip_id)), float(clip.duration_s))
            status = r["status"] if r["text"].strip() else "empty_output"
            row = [clip.clip_id, r["text"], 0.0, status, r["decoding"],
                   json.dumps(r["word_confidence"], ensure_ascii=False) if r["word_confidence"] else ""]
        except Exception as e:
            row = [clip.clip_id, "", 0.0, f"error: {type(e).__name__}: {e}"[:300], "", ""]
        row[2] = round(time.perf_counter() - t0, 3)
        rows.append(row)
        if k == min(10, len(todo)) and k <= CHECKPOINT_EVERY and all(str(x[3]).startswith("error") for x in rows):
            raise RuntimeError(f"the first {k} clips all failed: {rows[0][3]}")
        if len(rows) == CHECKPOINT_EVERY or k == len(todo):
            pd.DataFrame(rows, columns=COLUMNS).to_csv(out, mode="a", header=not out.exists(), index=False, encoding="utf-8")
            rows = []
            per = (time.perf_counter() - start) / k
            print(f"  {k}/{len(todo)} saved | {per:.2f} s per clip | about {per * (len(todo) - k) / 3600:.1f} h left", flush=True)


def read_audio(path):
    import soundfile as sf
    return sf.read(path, dtype="float32")[0]


def load_omnilingual():
    import torch
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
    pipe = ASRInferencePipeline(model_card="omniASR_LLM_1B_v2", device="cuda", dtype=torch.float16)

    def one(path, duration_s):
        text = pipe.transcribe([{"waveform": read_audio(path), "sample_rate": SAMPLE_RATE}],
                               lang=["urd_Arab"], batch_size=1)[0]
        return {"text": text, "decoding": "pipeline defaults", "word_confidence": None, "status": "ok"}

    return one


def load_whisper():
    import torch
    from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
    name = os.environ.get("R2_WHISPER") or "openai/whisper-large-v3"
    proc = AutoProcessor.from_pretrained(name)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(name, torch_dtype=torch.float16,
                                                      low_cpu_mem_usage=True).to("cuda").eval()
    tok = proc.tokenizer
    special = set(tok.all_special_ids)
    eos = model.generation_config.eos_token_id
    beams = model.generation_config.num_beams or 1

    def word_confidence(sequence, scores):
        # [[word, probability], ...]; a word's probability is the product of its tokens' probabilities
        words, ids, prob = [], [], 1.0
        for token, step in zip(sequence[-len(scores):].tolist(), scores):
            if token in special:
                continue
            p = torch.softmax(step[0].float(), dim=-1)[token].item()
            if tok.convert_ids_to_tokens(token).startswith("Ġ") and ids:
                words.append([tok.decode(ids).strip(), round(prob, 4)])
                ids, prob = [], 1.0
            ids.append(token)
            prob *= p
        if ids:
            words.append([tok.decode(ids).strip(), round(prob, 4)])
        return words

    def one(path, duration_s):
        audio = read_audio(path)
        if duration_s <= 30:
            feats = proc(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features.to("cuda", torch.float16)
            with torch.no_grad():
                out = model.generate(feats, language="urdu", task="transcribe",
                                     return_dict_in_generate=True, output_scores=True)
            seq = out.sequences[0]
            return {"text": tok.decode(seq, skip_special_tokens=True), "decoding": f"greedy, num_beams={beams}",
                    "word_confidence": word_confidence(seq, out.scores),
                    "status": "ok" if seq[-1].item() == eos else "cut_off"}
        inputs = proc(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt", truncation=False,
                      padding="longest", return_attention_mask=True).to("cuda", torch.float16)
        with torch.no_grad():
            ids = model.generate(**inputs, language="urdu", task="transcribe", return_timestamps=True)
        return {"text": proc.batch_decode(ids, skip_special_tokens=True)[0],
                "decoding": f"long-form 30 s windows, num_beams={beams}", "word_confidence": None, "status": "ok"}

    return one


def load_indic():
    from huggingface_hub import snapshot_download
    model_dir = snapshot_download("bodhan-ai/indic-transcribe-core", ignore_patterns=["nemo/*", "*.png"])
    sys.path.insert(0, model_dir)
    from indic_transcribe import IndicTranscribe
    asr = IndicTranscribe.from_pretrained(model_dir)
    if hasattr(asr, "to"):
        asr = asr.to("cuda")

    def as_text(output):
        if isinstance(output, str):
            return output
        if isinstance(output, (list, tuple)):
            return as_text(output[0])
        if isinstance(output, dict):
            return output.get("text") or output.get("transcript") or str(output)
        return getattr(output, "text", str(output))

    def one(path, duration_s):
        return {"text": as_text(asr(path, lang="ur")), "decoding": "single pass, model defaults",
                "word_confidence": None, "status": "ok"}

    return one


LOADERS = {"whisper": load_whisper, "omnilingual": load_omnilingual, "indic": load_indic}


# ---------------------------------------------------------------- merge

def merge():
    import jiwer
    samples = read_csv(DATA / "samples.csv")
    table = samples.drop(columns="repo_path").copy()
    table["reference_clean"] = table.reference.map(clean_urdu)
    reused = table.already_transcribed.astype(str) == "True"
    table["transcribed_on"] = reused.map({True: "kaggle_t4", False: "this_machine"})
    for stem in RECOGNISERS.values():
        old = read_csv(OLD / f"{stem}_transcripts.csv")
        new_path = DATA / "transcripts" / f"{stem}_transcripts.csv"
        new = read_csv(new_path) if new_path.exists() else pd.DataFrame(columns=COLUMNS)
        both = pd.concat([old, new]).drop_duplicates("clip_id", keep="first").set_index("clip_id").reindex(table.clip_id)
        table[stem] = both.transcript.fillna("").values
        table[f"{stem}_clean"] = table[stem].map(clean_urdu)
        table[f"{stem}_time_s"] = both.time_s.values
        table[f"{stem}_status"] = both.status.fillna("missing").values
        if stem == "whisper_large_v3":
            table["whisper_word_confidence"] = both.word_confidence.fillna("").values
    stems = list(RECOGNISERS.values())
    complete = (table[[f"{s}_status" for s in stems]] != "missing").all(axis=1)

    wer = {}
    for stem in stems:
        wer[stem] = [100 * jiwer.wer(r, h) if r and ok else float("nan")
                     for r, h, ok in zip(table.reference_clean, table[f"{stem}_clean"], complete)]
        table[f"{stem}_WER_%"] = pd.Series(wer[stem]).round(2).values
    # cleaning rule 5, train and dev only
    bad = table.split.isin(["train", "dev"]) & complete & (pd.DataFrame(wer).min(axis=1) > 60).values
    table.loc[bad, "excluded_reason"] = "all recognisers above 60% WER"
    table.loc[bad, "split"] = "excluded"
    table = table[complete & (table.split != "excluded")]
    table.to_csv(DATA / "all_recognisers_by_clip.csv", index=False, encoding="utf-8-sig")

    print(f"{len(table)} clips have all three transcripts "
          f"({int((~complete & (samples.split != 'excluded')).sum())} still missing); {int(bad.sum())} removed by rule 5")
    rows = []
    for (split, category), part in table.groupby(["split", "category"]):
        row = {"split": split, "category": category, "clips": len(part), "hours": round(pd.to_numeric(part.duration_s, errors="coerce").sum() / 3600, 2)}
        for stem in stems:
            row[f"{stem}_WER_%"] = round(100 * jiwer.wer(list(part.reference_clean), list(part[f"{stem}_clean"])), 2)
        rows.append(row)
    if rows:
        by_category = pd.DataFrame(rows)
        by_category.to_csv(DATA / "wer_by_category.csv", index=False)
        print(by_category.to_string(index=False))

    rows = []
    for stem in stems:
        path = DATA / "check" / f"{stem}_transcripts.csv"
        if not path.exists():
            continue
        new = read_csv(path).drop_duplicates("clip_id").set_index("clip_id")
        old = read_csv(OLD / f"{stem}_transcripts.csv").set_index("clip_id").loc[new.index]
        ref = samples.set_index("clip_id").loc[new.index].reference.map(clean_urdu)
        keep = ref.str.len() > 0
        a, b = old.transcript.map(clean_urdu), new.transcript.map(clean_urdu)
        rows.append({"recogniser": stem, "clips": len(new),
                     "identical_%": round(100 * float((a == b).mean()), 1),
                     "words_differing_%": round(100 * jiwer.wer(list(a[a.str.len() > 0]), list(b[a.str.len() > 0])), 2),
                     "WER_kaggle_%": round(100 * jiwer.wer(list(ref[keep]), list(a[keep])), 2),
                     "WER_this_machine_%": round(100 * jiwer.wer(list(ref[keep]), list(b[keep])), 2)})
    if rows:
        check = pd.DataFrame(rows)
        check.to_csv(DATA / "check_vs_kaggle.csv", index=False)
        print("\nSame clips, Kaggle T4 against this machine:")
        print(check.to_string(index=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "merge":
        merge()
    else:
        run_recogniser(RECOGNISERS[sys.argv[1]], sys.argv[2], LOADERS[sys.argv[1]])
