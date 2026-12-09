#!/usr/bin/env python3
"""Statistics and error analyses for the Urdu post-ASR correction paper.

Reads only files that are already in the repository (the per-clip transcripts and the
corrections written by experiments 02 to 06) and writes CSV tables to --out. Nothing is
re-run and no model is called. A system whose corrections file is missing (for example the
Gemini zero-shot run, experiment 02, or the Gemini disagreement run, experiment 05) is
skipped and listed in the log, so the script can be run again once those results exist.

Sections
  1. Reproduction check: WER, CER, S/D/I and the 1000-resample paired bootstrap of the
     experiment notebooks are recomputed and compared with the stored score files.
  2. Main table: WER, CER, S/D/I, hypothesis/reference length ratio per system and subset.
  3. Paired comparisons: difference in corpus WER with a percentile bootstrap interval
     (B = 10000), the share of resamples in which A has the lower WER, a bootstrap that
     resamples dependence clusters instead of clips, and a two-sided Wilcoxon signed-rank
     test on per-clip WER differences.
  4. Clip- and word-level effect of a correction: improved / unchanged / degraded clips,
     reference words fixed and broken, clips already error-free that were damaged.
  5. Shared versus unique errors among the three recognisers.
  5b. Error categories (deletion, insertion, word boundary, digits, Latin script, one-character, other).
  6. WER by reference length.
  7. Sensitivity to few-shot examples that also occur among the scored references.
  8. Cost and status counts taken from the corrections files.

WER is the corpus-level rate (summed edits over summed reference words), after the frozen
normaliser clean_urdu v1, exactly as in the notebooks.
"""
import argparse
import re
import string
import sys
import unicodedata
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXP = ROOT / "experiments" / "r1_gec_and_fusion_fleurs_us"

# ---------------------------------------------------------------- normaliser (clean_urdu v1)
_DIAC_RE = re.compile("[ؐ-ؚـً-ٰۖ-ۜ۟-۪ۨ-ۭ]")
_PUNCT = set(string.punctuation) | set("۔،؟؛٪।॥“”"
                                       "‘’—–…\xab\xbb‖‐‒\xb7")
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


# ---------------------------------------------------------------- systems
RECOGNISERS = {"whisper_large_v3": "Whisper-large-v3",
               "omnilingual_llm_1b_v2": "Omnilingual LLM 1B v2",
               "indic_transcribe_core": "Indic Transcribe Core"}
SHORT = {"whisper_large_v3": "W", "omnilingual_llm_1b_v2": "O", "indic_transcribe_core": "I"}

# key -> (corrections file relative to experiments/, condition value, notebook label, input recognisers)
REGISTRY = {}
for _stem, _name in RECOGNISERS.items():
    REGISTRY[f"base_{SHORT[_stem]}"] = (None, _stem, f"{_name} (baseline)", [_stem])
    for _key, _folder, _file, _lab in [
            ("gemma_zs", "02_gec_single_recogniser", "gec_zero_shot_gemma", "Gemma zero-shot"),
            ("gemma_fs", "02_gec_single_recogniser", "gec_few_shot_gemma", "Gemma few-shot"),
            ("gemini_zs", "02_gec_single_recogniser", "gec_zero_shot_gemini", "Gemini zero-shot"),
            ("gemini_fs", "02_gec_single_recogniser", "gec_few_shot_gemini", "Gemini few-shot"),
            ("gemma_3step", "06_three_step_gec", "three_step_gemma", "Gemma three-step")]:
        REGISTRY[f"{_key}_{SHORT[_stem]}"] = (f"{_folder}/results/corrections/{_file}.csv", _stem,
                                              f"{_name} + {_lab}", [_stem])
_ALL = list(RECOGNISERS)
REGISTRY["fusion_gemma"] = ("03_fusion_gec/results/corrections/fusion_few_shot_gemma.csv", "fusion",
                            "Gemma few-shot fusion", _ALL)
REGISTRY["fusion_gemini"] = ("03_fusion_gec/results/corrections/fusion_few_shot_gemini.csv", "fusion",
                             "Gemini few-shot fusion", _ALL)
REGISTRY["rover"] = ("04_fusion_rover/results/corrections/rover.csv", "rover", "ROVER voting", _ALL)
REGISTRY["dis_gemma_v2"] = ("05_disagreement_gec/results/corrections/disagreement_few_shot_gemma_v2.csv",
                            "disagreement_v2", "Gemma few-shot disagreement v2", _ALL)
REGISTRY["dis_gemini"] = ("05_disagreement_gec/results/corrections/disagreement_few_shot_gemini_v2.csv",
                          "disagreement_v2", "Gemini few-shot disagreement", _ALL)

# stored score files used for the reproduction check: (folder, file stem)
STORED = [("02_gec_single_recogniser", "gec_zero_shot_gemma"), ("02_gec_single_recogniser", "gec_few_shot_gemma"),
          ("02_gec_single_recogniser", "gec_few_shot_gemini"), ("02_gec_single_recogniser", "gec_zero_shot_gemini"),
          ("03_fusion_gec", "fusion_few_shot_gemma"),
          ("03_fusion_gec", "fusion_few_shot_gemini"), ("04_fusion_rover", "rover"),
          ("05_disagreement_gec", "disagreement_few_shot_gemma"),
          ("05_disagreement_gec", "disagreement_few_shot_gemma_v2"),
          ("05_disagreement_gec", "disagreement_few_shot_gemini_v2"), ("06_three_step_gec", "three_step_gemma")]

SUBSET_NAMES = ["FLEURS test + validation", "FLEURS train", "FLEURS all",
                "UrduSpeech benchmark", "UrduSpeech corpus", "UrduSpeech all"]
HEADLINE = ["FLEURS test + validation", "UrduSpeech benchmark", "UrduSpeech corpus"]
# notebook (dataset, subset) labels for the same six subsets, used only to match stored files
NOTEBOOK_SUBSET = dict(zip(SUBSET_NAMES, [
    ("FLEURS", "test + validation"), ("FLEURS", "train"), ("FLEURS", "test + validation + train"),
    ("UrduSpeech", "benchmark (human-checked references)"), ("UrduSpeech", "corpus (Gemini references)"),
    ("UrduSpeech", "benchmark + corpus")]))

LOG_LINES = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG_LINES.append(s)


# ---------------------------------------------------------------- per-clip edit counts
CATEGORIES = ["deletion", "insertion", "word_boundary", "digits", "latin", "one_char", "other_substitution"]
_DIGIT_RE = re.compile("[0-9٠-٩۰-۹]")
_LATIN_RE = re.compile("[A-Za-z]")


def classify_regions(r, h, chunks):
    """Merge neighbouring non-equal alignment chunks into error regions and count the edits of each
    region (substitutions + deletions + insertions) under one category. Categories, first match wins:
    deletion / insertion (one side of the region is empty); digits or latin (the hypothesis side has
    digits or Latin letters and the reference side has none); word_boundary (same letters once spaces are
    removed, i.e. a split or a merge); one_char (one word against one word, Levenshtein distance 1);
    other_substitution (everything else)."""
    cats = np.zeros(len(CATEGORIES), dtype=np.int64)
    region = []

    def flush():
        if not region:
            return
        rs, re_ = region[0].ref_start_idx, region[-1].ref_end_idx
        hs, he = region[0].hyp_start_idx, region[-1].hyp_end_idx
        R, H = r[rs:re_], h[hs:he]
        edits = sum(max(c.ref_end_idx - c.ref_start_idx, c.hyp_end_idx - c.hyp_start_idx) if c.type == "substitute"
                    else (c.ref_end_idx - c.ref_start_idx) + (c.hyp_end_idx - c.hyp_start_idx) for c in region)
        rj, hj = " ".join(R), " ".join(H)
        if not H:
            k = "deletion"
        elif not R:
            k = "insertion"
        elif _DIGIT_RE.search(hj) and not _DIGIT_RE.search(rj):
            k = "digits"
        elif _LATIN_RE.search(hj) and not _LATIN_RE.search(rj):
            k = "latin"
        elif rj.replace(" ", "") == hj.replace(" ", ""):
            k = "word_boundary"
        elif len(R) == 1 and len(H) == 1 and Levenshtein.distance(rj, hj) == 1:
            k = "one_char"
        else:
            k = "other_substitution"
        cats[CATEGORIES.index(k)] += edits
        region.clear()

    for c in chunks:
        if c.type == "equal":
            flush()
        else:
            region.append(c)
    flush()
    return cats


def align(ref, hyp):
    """Return (S, D, I, N, char_errors, char_N, hit mask over reference words, error-category counts)."""
    r = ref.split()
    n = len(r)
    if not hyp:
        cats = np.zeros(len(CATEGORIES), dtype=np.int64)
        cats[0] = n
        return 0, n, 0, n, len(ref), len(ref), np.zeros(n, dtype=bool), cats
    w = jiwer.process_words(ref, hyp)
    c = jiwer.process_characters(ref, hyp)
    mask = np.zeros(n, dtype=bool)
    for ch in w.alignments[0]:
        if ch.type == "equal":
            mask[ch.ref_start_idx:ch.ref_end_idx] = True
    cats = classify_regions(r, hyp.split(), w.alignments[0])
    return (w.substitutions, w.deletions, w.insertions, w.hits + w.substitutions + w.deletions,
            c.substitutions + c.deletions + c.insertions, c.hits + c.substitutions + c.deletions, mask, cats)


def load_clips():
    by = pd.read_csv(DATA / "transcripts" / "all_recognisers_by_clip.csv", keep_default_na=False)
    by["reference_words"] = by.reference_clean.str.split().str.len()
    scorable = (by.reference_clean.str.len() > 0).values
    is_f, is_u = by.dataset.eq("FLEURS").values, by.dataset.eq("UrduSpeech").values
    sub = by.subset.values
    masks = {"FLEURS test + validation": is_f & np.isin(sub, ["test", "validation"]),
             "FLEURS train": is_f & (sub == "train"), "FLEURS all": is_f,
             "UrduSpeech benchmark": is_u & (sub == "benchmark"),
             "UrduSpeech corpus": is_u & (sub == "corpus"), "UrduSpeech all": is_u}
    masks = {k: v & scorable for k, v in masks.items()}
    # dependence clusters for the clustered bootstrap
    # FLEURS: clips that read the same sentence. UrduSpeech: diarisation speaker label together with
    # subset and category (the labels are only known to be consistent inside one source recording).
    cl = []
    for cid, ds, ref in zip(by.clip_id, by.dataset, by.reference_clean):
        if ds == "FLEURS":
            cl.append("sentence:" + ref)
        else:
            m = re.search(r"(SPEAKER_\d+_[A-Za-z]+)", cid)
            cl.append("speaker:" + cid.split("/")[1] + ":" + (m.group(1).upper() if m else cid))
    by["cluster"] = pd.factorize(pd.Series(cl))[0]
    return by, masks


def build_systems(by):
    systems, skipped = {}, []
    for key, (path, cond, label, inputs) in REGISTRY.items():
        if path is None:
            hyp = list(by[f"{cond}_clean"])
            llm = None
        else:
            f = EXP / path
            if not f.exists():
                skipped.append((key, path))
                continue
            out = pd.read_csv(f, keep_default_na=False)
            o = (out[out.condition == cond].drop_duplicates("clip_id", keep="last")
                 .set_index("clip_id").reindex(by.clip_id))
            hyp = [clean_urdu(x) if isinstance(x, str) else "" for x in o.output.fillna("")]
            llm = o.reset_index(drop=True)
        rows = [align(r, h) if len(r) else (0, 0, 0, 0, 0, 0, np.zeros(0, dtype=bool), np.zeros(len(CATEGORIES), dtype=np.int64))
                for r, h in zip(by.reference_clean, hyp)]
        counts = np.array([x[:6] for x in rows], dtype=np.int64)
        systems[key] = dict(label=label, inputs=inputs, hyp=hyp, counts=counts,
                            hits=[x[6] for x in rows], cats=np.array([x[7] for x in rows]), llm=llm)
    return systems, skipped


def wer(c):
    return 100 * c[:, :3].sum() / c[:, 3].sum()


# ---------------------------------------------------------------- bootstrap helpers
def boot_iid(ea, eb, words, n, seed):
    idx = np.random.default_rng(seed).integers(0, len(words), size=(n, len(words)))
    return 100 * (ea[idx].sum(1) - eb[idx].sum(1)) / words[idx].sum(1)


def boot_cluster(ea, eb, words, groups, n, seed):
    ids, inv = np.unique(groups, return_inverse=True)
    k = len(ids)
    sa, sb, sw = (np.bincount(inv, weights=x, minlength=k) for x in (ea, eb, words))
    idx = np.random.default_rng(seed).integers(0, k, size=(n, k))
    return 100 * (sa[idx].sum(1) - sb[idx].sum(1)) / sw[idx].sum(1), k


# ---------------------------------------------------------------- sections
def section_reproduction(by, masks, systems, out):
    log("\n== 1. Reproduction of the stored scores")
    rows = []
    for folder, stem in STORED:
        sc_f = EXP / folder / "results" / "scores" / f"{stem}_scores.csv"
        vs_f = EXP / folder / "results" / "scores" / f"{stem}_vs_baseline.csv"
        if not sc_f.exists():
            continue
        sc = pd.read_csv(sc_f)
        vs = pd.read_csv(vs_f)
        by_label = {v["label"]: v for v in systems.values()}
        for sname, (ds, sb) in NOTEBOOK_SUBSET.items():
            m = masks[sname]
            for _, r in sc[(sc.dataset == ds) & (sc.subset == sb) & (sc.clips_scored == "all clips")].iterrows():
                v = by_label.get(r.version)
                if v is None:
                    continue
                c = v["counts"][m]
                mine = dict(wer=100 * c[:, :3].sum() / c[:, 3].sum(), cer=100 * c[:, 4].sum() / c[:, 5].sum(),
                            s=100 * c[:, 0].sum() / c[:, 3].sum(), d=100 * c[:, 1].sum() / c[:, 3].sum(),
                            i=100 * c[:, 2].sum() / c[:, 3].sum())
                rows.append(dict(file=stem, kind="score", subset=sname, item=r.version,
                                 max_abs_diff=max(abs(round(mine["wer"], 2) - r["WER_%"]),
                                                  abs(round(mine["cer"], 2) - r["CER_%"]),
                                                  abs(round(mine["s"], 2) - r["substitutions_%"]),
                                                  abs(round(mine["d"], 2) - r["deletions_%"]),
                                                  abs(round(mine["i"], 2) - r["insertions_%"]))))
            for _, r in vs[(vs.dataset == ds) & (vs.subset == sb) & (vs.clips_scored == "all clips")].iterrows():
                a, b = by_label.get(r.corrected), by_label.get(r.baseline)
                if a is None or b is None:
                    continue
                ea, eb = a["counts"][m, :3].sum(1), b["counts"][m, :3].sum(1)
                lo, hi = np.percentile(boot_iid(ea, eb, a["counts"][m, 3], 1000, 42), [2.5, 97.5])
                rows.append(dict(file=stem, kind="bootstrap", subset=sname, item=f"{r.corrected} vs {r.baseline}",
                                 max_abs_diff=max(abs(round(lo, 2) - r.interval_low), abs(round(hi, 2) - r.interval_high))))
    rep = pd.DataFrame(rows)
    rep.to_csv(out / "reproduction_check.csv", index=False, encoding="utf-8-sig")
    bad = rep[rep.max_abs_diff > 0.011]
    log(f"   {len(rep)} stored values compared; {len(bad)} differ by more than 0.01 (rounding).")
    if len(bad):
        log(bad.to_string(index=False))
    return rep


def section_main_table(masks, systems, out):
    log("\n== 2. Main table")
    rows = []
    for sname in SUBSET_NAMES:
        m = masks[sname]
        for key, v in systems.items():
            c = v["counts"][m]
            n = c[:, 3].sum()
            rows.append(dict(subset=sname, clips=int(m.sum()), reference_words=int(n), system=key, label=v["label"],
                             WER=round(wer(c), 2), CER=round(100 * c[:, 4].sum() / c[:, 5].sum(), 2),
                             sub=round(100 * c[:, 0].sum() / n, 2), dele=round(100 * c[:, 1].sum() / n, 2),
                             ins=round(100 * c[:, 2].sum() / n, 2),
                             length_ratio=round((n - c[:, 1].sum() + c[:, 2].sum()) / n, 3)))
    t = pd.DataFrame(rows)
    t.to_csv(out / "main_table.csv", index=False, encoding="utf-8-sig")
    log(t[t.subset.isin(HEADLINE)].pivot_table(index="system", columns="subset", values="WER", sort=False).to_string())
    return t


def comparison_list(systems):
    pairs = []
    have = lambda *k: all(x in systems for x in k)
    for s in "WOI":
        for c in ("gemma_zs", "gemma_fs", "gemini_zs", "gemini_fs", "gemma_3step"):
            if have(f"{c}_{s}", f"base_{s}"):
                pairs.append((f"{c}_{s}", f"base_{s}", "corrector vs its input recogniser"))
        if have(f"gemma_fs_{s}", f"gemma_zs_{s}"):
            pairs.append((f"gemma_fs_{s}", f"gemma_zs_{s}", "few-shot vs zero-shot (Gemma)"))
        if have(f"gemini_fs_{s}", f"gemini_zs_{s}"):
            pairs.append((f"gemini_fs_{s}", f"gemini_zs_{s}", "few-shot vs zero-shot (Gemini)"))
        if have(f"gemini_fs_{s}", f"gemma_fs_{s}"):
            pairs.append((f"gemini_fs_{s}", f"gemma_fs_{s}", "Gemini vs Gemma (few-shot)"))
        if have(f"gemma_3step_{s}", f"gemma_fs_{s}"):
            pairs.append((f"gemma_3step_{s}", f"gemma_fs_{s}", "three-step vs single-pass (Gemma)"))
    for f in ("fusion_gemma", "fusion_gemini", "rover", "dis_gemma_v2", "dis_gemini"):
        for s in "WOI":
            if have(f, f"base_{s}"):
                pairs.append((f, f"base_{s}", "fusion vs a single recogniser"))
    for f in ("fusion_gemma", "fusion_gemini", "dis_gemma_v2", "dis_gemini"):
        if have(f, "rover"):
            pairs.append((f, "rover", "LLM fusion vs ROVER"))
    for f, g in (("fusion_gemma", "gemma_fs_I"), ("fusion_gemini", "gemini_fs_I"), ("dis_gemma_v2", "gemma_fs_I"),
                 ("dis_gemma_v2", "gemma_fs_I")):
        if have(f, g):
            pairs.append((f, g, "fusion vs correcting the best recogniser alone"))
    if have("fusion_gemma", "fusion_gemini"):
        pairs.append(("fusion_gemini", "fusion_gemma", "Gemini vs Gemma (fusion)"))
    for a, b in (("O", "W"), ("I", "W"), ("I", "O")):
        pairs.append((f"base_{a}", f"base_{b}", "recogniser vs recogniser"))
    seen, uniq = set(), []
    for p in pairs:
        if p[:2] not in seen:
            seen.add(p[:2])
            uniq.append(p)
    return uniq


def section_comparisons(by, masks, systems, out, B):
    log(f"\n== 3. Paired comparisons (B = {B}, seed 42)")
    rows = []
    for sname in SUBSET_NAMES:
        m = masks[sname]
        groups = by.cluster.values[m]
        words = systems["base_W"]["counts"][m, 3].astype(float)
        for a, b, family in comparison_list(systems):
            ea = systems[a]["counts"][m, :3].sum(1).astype(float)
            eb = systems[b]["counts"][m, :3].sum(1).astype(float)
            d = boot_iid(ea, eb, words, B, 42)
            dc, k = boot_cluster(ea, eb, words, groups, B, 42)
            diff = 100 * (ea.sum() - eb.sum()) / words.sum()
            clip_d = (ea - eb) / words
            nz = int((clip_d != 0).sum())
            p = stats.wilcoxon(clip_d).pvalue if nz > 0 else np.nan
            lo, hi = np.percentile(d, [2.5, 97.5])
            clo, chi = np.percentile(dc, [2.5, 97.5])
            rows.append(dict(subset=sname, family=family, A=a, B=b, WER_A=round(100 * ea.sum() / words.sum(), 2),
                             WER_B=round(100 * eb.sum() / words.sum(), 2), diff_A_minus_B=round(diff, 2),
                             ci_low=round(lo, 2), ci_high=round(hi, 2),
                             P_A_lower=round(float((d < 0).mean()), 4),
                             cluster_ci_low=round(clo, 2), cluster_ci_high=round(chi, 2), clusters=k, clips=int(m.sum()),
                             wilcoxon_p=p, clips_with_difference=nz))
    t = pd.DataFrame(rows)
    t.to_csv(out / "paired_comparisons.csv", index=False, encoding="utf-8-sig")
    h = t[t.subset.isin(HEADLINE) & t.family.isin(["corrector vs its input recogniser", "fusion vs a single recogniser"])]
    log(h[["subset", "A", "B", "diff_A_minus_B", "ci_low", "ci_high", "cluster_ci_low", "cluster_ci_high",
           "P_A_lower"]].to_string(index=False))
    return t


def hit_arrays(systems, key, m_idx):
    return [systems[key]["hits"][i] for i in m_idx]


def section_effects(masks, systems, out):
    log("\n== 4. Effect of a correction on clips and reference words")
    rows = []
    pairs = [(a, b) for a, b, fam in comparison_list(systems)
             if fam in ("corrector vs its input recogniser", "fusion vs a single recogniser", "LLM fusion vs ROVER")]
    for sname in SUBSET_NAMES:
        m = masks[sname]
        idx = np.flatnonzero(m)
        for a, b in pairs:
            ca, cb = systems[a]["counts"][idx], systems[b]["counts"][idx]
            ea, eb = ca[:, :3].sum(1), cb[:, :3].sum(1)
            fixed = broken = both_right = both_wrong = 0
            for i in idx:
                ha, hb = systems[a]["hits"][i], systems[b]["hits"][i]
                fixed += int((ha & ~hb).sum())
                broken += int((~ha & hb).sum())
                both_right += int((ha & hb).sum())
                both_wrong += int((~ha & ~hb).sum())
            ha_txt = np.array(systems[a]["hyp"], dtype=object)[idx]
            hb_txt = np.array(systems[b]["hyp"], dtype=object)[idx]
            changed = ha_txt != hb_txt
            clean_in = eb == 0
            rows.append(dict(subset=sname, A=a, B=b, clips=len(idx),
                             changed_pct=round(100 * changed.mean(), 1),
                             improved_pct=round(100 * (ea < eb).mean(), 1),
                             unchanged_pct=round(100 * (ea == eb).mean(), 1),
                             degraded_pct=round(100 * (ea > eb).mean(), 1),
                             improved_clips=int((ea < eb).sum()), degraded_clips=int((ea > eb).sum()),
                             words_fixed=fixed, words_broken=broken, words_both_wrong=both_wrong,
                             words_both_right=both_right,
                             inserted_words_change=int(ca[:, 2].sum() - cb[:, 2].sum()),
                             B_errorfree_clips=int(clean_in.sum()),
                             B_errorfree_damaged=int((clean_in & (ea > 0)).sum()),
                             B_errorfree_damaged_pct=round(100 * (clean_in & (ea > 0)).sum() / max(clean_in.sum(), 1), 1)))
    t = pd.DataFrame(rows)
    t.to_csv(out / "correction_effects.csv", index=False, encoding="utf-8-sig")
    h = t[t.subset.isin(HEADLINE) & t.B.str.startswith("base_") & t.A.str.contains("gemini_fs|gemma_fs|fusion_gemini|rover")]
    log(h[["subset", "A", "B", "improved_pct", "unchanged_pct", "degraded_pct", "words_fixed", "words_broken",
           "B_errorfree_damaged_pct"]].to_string(index=False))
    return t


def section_categories(masks, systems, out):
    log("\n== 5b. Error categories (counts of edits, % of reference words)")
    keys = [k for k in ("base_W", "base_O", "base_I", "gemma_fs_W", "gemma_fs_O", "gemma_fs_I", "gemini_fs_W",
                        "gemini_fs_O", "gemini_fs_I", "gemma_3step_W", "gemma_3step_O", "gemma_3step_I", "rover",
                        "fusion_gemma", "fusion_gemini", "dis_gemma_v2") if k in systems]
    rows = []
    for sname in SUBSET_NAMES:
        m = masks[sname]
        n = systems["base_W"]["counts"][m, 3].sum()
        for k in keys:
            c = systems[k]["cats"][m].sum(0)
            assert c.sum() == systems[k]["counts"][m, :3].sum(), (k, sname)
            for cat, v in zip(CATEGORIES, c):
                rows.append(dict(subset=sname, system=k, category=cat, edits=int(v), pct_of_reference_words=round(100 * v / n, 2)))
    t = pd.DataFrame(rows)
    t.to_csv(out / "error_categories.csv", index=False, encoding="utf-8-sig")
    for sname in HEADLINE:
        log(sname)
        log(t[(t.subset == sname) & t.system.isin(["base_W", "base_O", "base_I"])].pivot_table(
            index="category", columns="system", values="pct_of_reference_words", sort=False).to_string())


def section_error_overlap(masks, systems, out):
    log("\n== 5. Shared versus unique recogniser errors")
    rows_e = []
    for sname in SUBSET_NAMES:
        m = masks[sname]
        idx = np.flatnonzero(m)
        # word-level overlap of recogniser errors, per reference word
        miss = np.concatenate([np.stack([~systems[f"base_{s}"]["hits"][i] for s in "WOI"], 1) for i in idx])
        n = len(miss)
        k = miss.sum(1)
        rows_e.append(dict(subset=sname, reference_words=n,
                           missed_by_all_three_pct=round(100 * (k == 3).sum() / n, 2),
                           missed_by_exactly_two_pct=round(100 * (k == 2).sum() / n, 2),
                           missed_by_exactly_one_pct=round(100 * (k == 1).sum() / n, 2),
                           missed_by_none_pct=round(100 * (k == 0).sum() / n, 2),
                           **{f"{s}_missed_words": int(miss[:, j].sum()) for j, s in enumerate("WOI")},
                           **{f"{s}_missed_also_by_both_others_pct": round(100 * (miss[:, j] & (k == 3)).sum() / miss[:, j].sum(), 1)
                              for j, s in enumerate("WOI")},
                           **{f"{s}_missed_but_another_correct_pct": round(100 * (miss[:, j] & (k < 3)).sum() / miss[:, j].sum(), 1)
                              for j, s in enumerate("WOI")},
                           **{f"{s}_missed_but_both_others_correct_pct": round(100 * (miss[:, j] & (k == 1)).sum() / miss[:, j].sum(), 1)
                              for j, s in enumerate("WOI")}))
    e = pd.DataFrame(rows_e)
    e.to_csv(out / "error_overlap.csv", index=False, encoding="utf-8-sig")
    log(e[["subset", "missed_by_all_three_pct", "missed_by_exactly_one_pct", "I_missed_but_another_correct_pct"]].to_string(index=False))


def section_length(by, masks, systems, out):
    log("\n== 6. WER by reference length")
    ref_len = by.reference_words.values
    pool = ref_len[masks["FLEURS test + validation"] | masks["UrduSpeech all"]]
    edges = np.unique(np.percentile(pool, [25, 50, 75]).round().astype(int))
    labels, bounds = [], [0] + list(edges) + [10 ** 6]
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        labels.append(f"{lo + 1}-{hi}" if hi < 10 ** 6 else f">{lo}")
    log("   bin edges (quartiles of reference length over FLEURS test + validation and UrduSpeech):", edges.tolist())
    keys = [k for k in ("base_W", "base_O", "base_I", "gemini_fs_W", "gemini_fs_O", "gemini_fs_I", "gemma_fs_I",
                        "fusion_gemini", "fusion_gemma", "rover", "dis_gemma_v2") if k in systems]
    rows = []
    for sname in ("FLEURS test + validation", "UrduSpeech all"):
        m = masks[sname]
        for lab, lo, hi in zip(labels, bounds[:-1], bounds[1:]):
            mm = m & (ref_len > lo) & (ref_len <= hi)
            if not mm.any():
                continue
            for k in keys:
                c = systems[k]["counts"][mm]
                rows.append(dict(subset=sname, length_bin=lab, clips=int(mm.sum()), reference_words=int(c[:, 3].sum()),
                                 system=k, WER=round(wer(c), 2)))
    t = pd.DataFrame(rows)
    t.to_csv(out / "wer_by_length.csv", index=False, encoding="utf-8-sig")
    log(t.pivot_table(index=["subset", "length_bin", "clips"], columns="system", values="WER", sort=False)[keys].to_string())


def section_leakage(by, masks, systems, out):
    log("\n== 7. Few-shot example sentences that also occur among the scored references")
    ex = pd.read_csv(DATA / "few_shot_examples.csv", keep_default_na=False)
    ex_ref = {clean_urdu(r): cid for cid, r in zip(ex.clip_id, ex.reference)}
    leak = by.reference_clean.isin(ex_ref).values
    hit = by[leak][["clip_id", "dataset", "subset", "reference_clean"]].copy()
    hit["example_clip"] = hit.reference_clean.map(ex_ref)
    hit.to_csv(out / "few_shot_overlap_clips.csv", index=False, encoding="utf-8-sig")
    log(f"   {leak.sum()} scored clip(s) share a normalised reference with a few-shot example")
    if leak.any():
        log(hit[["clip_id", "example_clip"]].to_string(index=False))
    rows = []
    for sname in HEADLINE:
        m = masks[sname]
        for key in systems:
            if not any(t in key for t in ("_fs_", "fusion_", "dis_", "3step")):
                continue
            c_all, c_ex = systems[key]["counts"][m], systems[key]["counts"][m & ~leak]
            rows.append(dict(subset=sname, system=key, clips_all=int(m.sum()), clips_excluding=int((m & ~leak).sum()),
                             WER_all=round(wer(c_all), 2), WER_excluding=round(wer(c_ex), 2)))
    pd.DataFrame(rows).to_csv(out / "few_shot_leakage_sensitivity.csv", index=False, encoding="utf-8-sig")


def section_cost(systems, out):
    log("\n== 8. Cost and status counts from the corrections files")
    rows = []
    for key, v in systems.items():
        if v["llm"] is None:
            continue
        l = v["llm"]
        row = dict(system=key, label=v["label"], clips=len(l), calls=int(l.calls.astype(float).sum()),
                   tokens_in=int(l.tokens_in.astype(float).sum()), tokens_out=int(l.tokens_out.astype(float).sum()),
                   summed_call_minutes=round(l.llm_seconds.astype(float).sum() / 60, 1))
        if "blanks" in l.columns:
            row["blanks"] = int(pd.to_numeric(l.blanks, errors="coerce").sum())
            row["blanks_filled"] = int(pd.to_numeric(l.blanks_filled, errors="coerce").sum())
        for st, n in l.status.value_counts().items():
            row[f"status_{st}"] = int(n)
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(out / "cost_and_status.csv", index=False, encoding="utf-8-sig")
    log(t[["system", "calls", "tokens_in", "tokens_out", "summed_call_minutes"]].to_string(index=False))


def _letter_map(text):
    """Only the Unicode part of the normaliser: NFC and the letter-form mapping (no diacritic, punctuation or token removal)."""
    t = unicodedata.normalize("NFC", str(text))
    return " ".join("".join(_UMAP.get(ch, ch) for ch in t).split())


def section_normalisation(by, masks, out):
    log("\n== 9. Effect of the normaliser on WER, and description of the evaluation clips")
    rows = []
    for sname in SUBSET_NAMES[:2] + SUBSET_NAMES[3:5]:
        idx = np.flatnonzero(masks[sname])
        for stem, name in RECOGNISERS.items():
            tot = {"raw": [0, 0], "letters only": [0, 0], "full normaliser": [0, 0]}
            for i in idx:
                raw_ref = " ".join(str(by.reference.iloc[i]).split())
                raw_hyp = " ".join(str(by[stem].iloc[i]).split())
                variants = {"raw": (raw_ref, raw_hyp),
                            "letters only": (_letter_map(raw_ref), _letter_map(raw_hyp)),
                            "full normaliser": (by.reference_clean.iloc[i], by[f"{stem}_clean"].iloc[i])}
                for k, (r, h) in variants.items():
                    n = len(r.split())
                    if n == 0:
                        continue
                    if not h:
                        tot[k][0] += n
                    else:
                        w = jiwer.process_words(r, h)
                        tot[k][0] += w.substitutions + w.deletions + w.insertions
                    tot[k][1] += n
            rows.append(dict(subset=sname, recogniser=name,
                             **{f"WER_{k}": round(100 * e / n, 2) for k, (e, n) in tot.items()}))
    t = pd.DataFrame(rows)
    t.to_csv(out / "normalisation_effect.csv", index=False, encoding="utf-8-sig")
    log(t.to_string(index=False))
    # description of the clips: distinct sentences, speakers, categories
    desc = []
    for sname in SUBSET_NAMES:
        m = masks[sname]
        d = by[m]
        row = dict(subset=sname, clips=int(m.sum()), distinct_normalised_references=int(d.reference_clean.nunique()),
                   distinct_clusters=int(d.cluster.nunique()))
        if sname.startswith("Urdu"):
            for cat, n in d.category.str.lower().value_counts().items():
                row[f"category_{cat}"] = int(n)
        desc.append(row)
    pd.DataFrame(desc).to_csv(out / "clip_description.csv", index=False, encoding="utf-8-sig")
    log(pd.DataFrame(desc).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "analysis" / "paper_statistics"))
    ap.add_argument("--resamples", type=int, default=10000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    log(f"python {sys.version.split()[0]}; numpy {np.__version__}; pandas {pd.__version__}; scipy {__import__('scipy').__version__}")
    by, masks = load_clips()
    log("clips:", {k: int(v.sum()) for k, v in masks.items()})
    systems, skipped = build_systems(by)
    log(f"systems loaded: {len(systems)}")
    for k, p in skipped:
        log(f"   skipped (file not present): {k}  [{p}]")

    section_reproduction(by, masks, systems, out)
    section_main_table(masks, systems, out)
    section_comparisons(by, masks, systems, out, a.resamples)
    section_effects(masks, systems, out)
    section_error_overlap(masks, systems, out)
    section_categories(masks, systems, out)
    section_length(by, masks, systems, out)
    section_leakage(by, masks, systems, out)
    section_cost(systems, out)
    section_normalisation(by, masks, out)
    (out / "log.txt").write_text("\n".join(LOG_LINES), encoding="utf-8")


if __name__ == "__main__":
    main()
