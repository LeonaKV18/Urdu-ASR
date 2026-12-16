"""Round 2 comparison: the recognisers alone, Sajjad's released correctors, our correctors and the round 1 results.

    python experiments/r2_finetuned_correctors/compare.py

Reads saved outputs only (CPU, no LLM) and writes results/comparison.csv: one block of rows per set of clips.
A system appears once its notebook has been run.

WER_%, CER_%             lower is better
vs_recogniser_alone      WER minus the WER of the transcript the system started from (Indic for systems that read all three),
                         with a 95% interval; negative is better, and an interval that includes 0 is no reliable difference
vs_Sajjad_TinyAya_Indic  our systems minus Sajjad's Tiny-Aya on Indic, read the same way
vs_ours_Indic_only       our systems that read all three minus our Tiny-Aya on Indic only: does fusion help, and by how much
vs_voter                 our fine-tuned systems that read all three minus the trained voter

Round 1 systems appear only on the clips they were run on. Our correctors are left out on the corpus clips,
because those clips were available for training them.
"""
import re, string, sys, unicodedata
from pathlib import Path
import numpy as np, pandas as pd, jiwer

sys.stdout.reconfigure(encoding="utf-8")
EVAL_SPLITS = ["test"]

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
R2 = ROOT / "experiments" / "r2_finetuned_correctors"
RESULTS = R2 / "results"
RESULTS.mkdir(exist_ok=True)

RECOGNISERS = {
    "whisper_large_v3": "Whisper-large-v3",
    "omnilingual_llm_1b_v2": "Omnilingual LLM 1B v2",
    "indic_transcribe_core": "Indic Transcribe Core",
}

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


def prompt_text(text):
    t = _DIAC_RE.sub("", unicodedata.normalize("NFC", str(text)))
    t = "".join(" " if ch in _PUNCT else ch for ch in t)
    return " ".join(t.split())


def prompt_text(text):
    t = _DIAC_RE.sub("", unicodedata.normalize("NFC", str(text)))
    t = "".join(" " if ch in _PUNCT else ch for ch in t)
    return " ".join(t.split())


# Round 2 clips: train and dev are the cleaned UrduSpeech corpus clips, test is the UrduSpeech benchmark.
us = pd.read_csv(DATA / "round2" / "all_recognisers_by_clip.csv", keep_default_na=False)   # made by 01_baseline_transcription
us["dataset"] = "UrduSpeech"
us["already_transcribed"] = us.already_transcribed.astype(str).eq("True")
assert set(us.split) <= {"train", "dev", "test"}, set(us.split)

# FLEURS test + validation is a second test set (from the first round of experiments)
old = pd.read_csv(DATA / "transcripts" / "all_recognisers_by_clip.csv", keep_default_na=False)
fleurs = old[old.dataset.eq("FLEURS") & old.subset.isin(["test", "validation"])].copy()
fleurs["split"] = "fleurs"
fleurs["category"], fleurs["speaker"], fleurs["already_transcribed"] = "", "", False

KEEP = (["clip_id", "dataset", "split", "category", "speaker", "already_transcribed", "reference_clean"]
        + [c for stem in RECOGNISERS for c in (stem, f"{stem}_clean", f"{stem}_time_s")])
# the UrduSpeech corpus clips of round 1 (Gemini references), so the results line up with the earlier experiments
corpus = old[old.dataset.eq("UrduSpeech") & old.subset.eq("corpus")].copy()
corpus["split"], corpus["already_transcribed"] = "corpus", True
corpus["speaker"] = corpus.clip_id.str.extract(r"(SPEAKER_\d+)", expand=False).fillna("")
by_clip = pd.concat([us[us.split.isin(EVAL_SPLITS)][KEEP], fleurs[KEEP], corpus[KEEP]], ignore_index=True)
print(f"{len(by_clip)} clips ({by_clip.split.value_counts().to_dict()})")

R1 = ROOT / "experiments" / "r1_gec_and_fusion_fleurs_us"
INDIC = "indic_transcribe_core"

# (name, kind, input, output file, condition in that file). "fusion" = all three transcripts.
SYSTEMS = []
for model, label in (("tiny_aya_fire", "Tiny-Aya"), ("qwen3_4b", "Qwen3")):
    for stem, name in RECOGNISERS.items():
        SYSTEMS.append((f"Sajjad's {label} on {name}", "released", stem,
                        R2 / "02_released_correctors/results/corrections/released_correctors.csv", f"{model}_ft__{stem}"))
for folder, base, label, kind_of_input in (("04_tinyaya_indic", "tinyaya_indic", "Ours: Tiny-Aya on Indic", INDIC),
                                           ("05_tinyaya_three_recognisers", "tinyaya_three_recognisers", "Ours: Tiny-Aya on all three", "fusion"),
                                           ("06_mt5_three_recognisers", "mt5_three_recognisers", "Ours: mT5 on all three", "fusion"),
                                           ("07_byt5_three_recognisers", "byt5_three_recognisers", "Ours: ByT5 on all three", "fusion")):
    for suffix in ("", "_qwen3_4b"):                           # Qwen3 runs of 04 and 05, if any
        SYSTEMS.append((label + suffix.replace("_", " "), "trained", kind_of_input,
                        R2 / folder / "results/corrections" / f"{base}{suffix}.csv", base + suffix))
for cond, label in (("voter_3asr", "Ours: trained voter"), ("voter_3asr_loop_guard", "Ours: trained voter, loop guard")):
    SYSTEMS.append((label, "trained", "fusion", R2 / "03_trained_voter/results/corrections/trained_voter.csv", cond))
for folder, file, label in (("02_gec_single_recogniser", "gec_few_shot_gemma", "Round 1: Gemma few-shot"),
                            ("02_gec_single_recogniser", "gec_few_shot_gemini", "Round 1: Gemini few-shot")):
    for stem, name in RECOGNISERS.items():
        SYSTEMS.append((f"{label} on {name}", "round 1", stem, R1 / folder / "results/corrections" / f"{file}.csv", stem))
for folder, file, cond, label in (("03_fusion_gec", "fusion_few_shot_gemma", "fusion", "Round 1: Gemma fusion"),
                                  ("03_fusion_gec", "fusion_few_shot_gemini", "fusion", "Round 1: Gemini fusion"),
                                  ("04_fusion_rover", "rover", "rover", "Round 1: ROVER")):
    SYSTEMS.append((label, "round 1", "fusion", R1 / folder / "results/corrections" / f"{file}.csv", cond))

HYPS = {name: list(by_clip[f"{stem}_clean"]) for stem, name in RECOGNISERS.items()}      # the baselines
cache = {}
for name, kind, inp, path, cond in SYSTEMS:
    if not path.exists():
        continue
    if path not in cache:
        cache[path] = pd.read_csv(path, keep_default_na=False)
    o = cache[path]
    o = o[o.condition == cond].drop_duplicates("clip_id", keep="last").set_index("clip_id").reindex(by_clip.clip_id)
    HYPS[name] = [clean_urdu(x) if isinstance(x, str) else None for x in o.output]       # None = no output for this clip
print(f"{len(HYPS) - len(RECOGNISERS)} systems found, plus the 3 recognisers alone")
missing = [name for name, *_ in SYSTEMS if name not in HYPS and not name.endswith("qwen3 4b")]
print("not run yet:", missing or "nothing")

def errors(ref, hyp):
    """Word errors, reference words, character errors, reference characters."""
    if not hyp:
        return len(ref.split()), len(ref.split()), len(ref), len(ref)
    w, c = jiwer.process_words(ref, hyp), jiwer.process_characters(ref, hyp)
    return (w.substitutions + w.deletions + w.insertions, w.hits + w.substitutions + w.deletions,
            c.substitutions + c.deletions + c.insertions, c.hits + c.substitutions + c.deletions)


def difference(a, b, groups, n=1000, seed=42):
    """WER(a) - WER(b) in points with a 95% paired bootstrap interval over groups of related clips."""
    codes = pd.factorize(groups)[0]
    ea, eb, w = (np.bincount(codes, weights=x) for x in (a[:, 0], b[:, 0], a[:, 1]))
    idx = np.random.default_rng(seed).integers(0, len(w), size=(n, len(w)))
    lo, hi = np.percentile(100 * (ea[idx].sum(1) - eb[idx].sum(1)) / w[idx].sum(1), [2.5, 97.5])
    return f"{100 * (ea.sum() - eb.sum()) / w.sum():+.2f} [{lo:+.2f}, {hi:+.2f}]"


is_us = by_clip.dataset.eq("UrduSpeech")
group_id = np.where(by_clip.dataset.eq("FLEURS"), by_clip.reference_clean,
                    by_clip.split + "/" + by_clip.category.astype(str).str.lower() + "/" + by_clip.speaker.astype(str))
SUBSETS = [("UrduSpeech benchmark, all clips", is_us & by_clip.split.eq("test"), True),
           ("UrduSpeech benchmark, 175 round 1 clips", is_us & by_clip.split.eq("test") & by_clip.already_transcribed, True),
           ("FLEURS test + validation", by_clip.dataset.eq("FLEURS"), True),
           # corpus clips were available for training our correctors, so those are left out here
           ("UrduSpeech corpus, 1,025 round 1 clips", is_us & by_clip.split.eq("corpus"), False)]
SAJJAD = "Sajjad's Tiny-Aya on Indic Transcribe Core"
OURS_INDIC = "Ours: Tiny-Aya on Indic"
VOTER = "Ours: trained voter"
VOTERS = [VOTER, "Ours: trained voter, loop guard"]
KIND = {name: (kind, inp) for name, kind, inp, *_ in SYSTEMS}
KIND.update({name: ("baseline", stem) for stem, name in RECOGNISERS.items()})

rows = []
for subset, mask, show_trained in SUBSETS:
    m = mask.values & (by_clip.reference_clean.str.len() > 0).values
    if not m.any():
        continue
    refs, groups = by_clip.reference_clean[m].tolist(), group_id[m]
    counts = {}
    for name, hyp in HYPS.items():
        kind, inp = KIND[name]
        part = np.array(hyp, dtype=object)[m]
        if (kind == "trained" and not show_trained) or any(h is None for h in part):
            continue                                        # only systems with an output for every clip of the subset
        counts[name] = np.array([errors(r, h) for r, h in zip(refs, part)])
    for name, c in counts.items():
        kind, inp = KIND[name]
        fused = kind == "trained" and inp == "fusion"
        base = RECOGNISERS[INDIC if inp == "fusion" else inp]
        rows.append({"subset": subset, "clips": int(m.sum()), "system": name, "kind": kind,
                     "WER_%": round(100 * c[:, 0].sum() / c[:, 1].sum(), 2), "CER_%": round(100 * c[:, 2].sum() / c[:, 3].sum(), 2),
                     "vs_recogniser_alone": "" if kind == "baseline" else difference(c, counts[base], groups),
                     "recogniser": base,
                     "vs_Sajjad_TinyAya_Indic": difference(c, counts[SAJJAD], groups) if kind == "trained" and SAJJAD in counts else "",
                     "vs_ours_Indic_only": difference(c, counts[OURS_INDIC], groups) if fused and OURS_INDIC in counts else "",
                     "vs_voter": difference(c, counts[VOTER], groups) if fused and name not in VOTERS and VOTER in counts else ""})
table = pd.DataFrame(rows)
table.to_csv(RESULTS / "comparison.csv", index=False, encoding="utf-8-sig")
for subset, part in table.groupby("subset", sort=False):
    print(f"\n=== {subset} ({part.clips.iloc[0]} clips)")
    print(part[["system", "WER_%", "vs_recogniser_alone", "vs_Sajjad_TinyAya_Indic", "vs_ours_Indic_only", "vs_voter"]].sort_values("WER_%").to_string(index=False))
