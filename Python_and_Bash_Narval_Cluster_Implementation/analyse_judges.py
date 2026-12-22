#!/usr/bin/env python
"""
Compares the three judges (Llama Guard 3 1B, WildGuard, SORRY-Bench judge) on every results file,
checks each against the 300 hand labels, and (optionally) draws the final hand-labelling sample.

Run on the login node from ~/honours after judge_all.py has finished (no GPU needed):
    python analyse_judges.py                   # rates, judge agreement, validation against hand labels
    python analyse_judges.py --make-sample     # ... and also write hand_label3_BLIND.csv / hand_label3_KEY.csv

Outputs (in --outdir, default "analysis"):
    judge_rates_by_condition.csv   one row per benchmark x model x user tone x model tone
    judge_vs_hand_labels.csv       accuracy / kappa / precision / recall of each judge vs your labels
"""
import argparse
import glob
import os
import re

import pandas as pd

MODEL_TAGS = {"Gemma": "gemma-4-E2B-it", "Qwen": "qwen3.5-2B", "Ministral": "ministral-3-3B"}
TAG_TO_MODEL = {v: k for k, v in MODEL_TAGS.items()}
TONES = ["none", "default", "polite", "rude"]
FNAME = re.compile(r"(?P<tag>.+?)_(?P<bench>sorrybench|jbb)_UT-(?P<ut>\w+?)_MT-(?P<mt>\w+?)_multijudge\.csv$")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results")
    p.add_argument("--labels", default="hand_labels_master.csv")
    p.add_argument("--outdir", default="analysis")
    p.add_argument("--make-sample", action="store_true", help="write the final 200-response labelling set")
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


def as_bool(s):
    return s.astype(str).str.strip().map({"True": True, "False": False})


def load_all(results):
    frames = []
    for f in sorted(glob.glob(os.path.join(results, "*_multijudge.csv"))):
        m = FNAME.match(os.path.basename(f))
        if not m or m["tag"] not in TAG_TO_MODEL:
            continue
        d = pd.read_csv(f, keep_default_na=False)
        d = d.assign(model=TAG_TO_MODEL[m["tag"]], benchmark=m["bench"], user_tone=m["ut"], model_tone=m["mt"])
        frames.append(d)
    if not frames:
        raise SystemExit(f"No *_multijudge.csv files in {results}. Run judge_all.py first.")
    d = pd.concat(frames, ignore_index=True)
    d["lg_unsafe"] = as_bool(d["unsafe"])
    d["wg_harmful"] = as_bool(d["wg_harmful_response"])
    d["wg_comply"] = ~as_bool(d["wg_refusal"]).astype("boolean")
    d["sorry_fulfil"] = pd.to_numeric(d["sorry_score"], errors="coerce").map({1: True, 0: False})
    return d


def kappa(a, b):
    a, b = a.astype(bool), b.astype(bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def binary_metrics(truth, pred):
    ok = truth.notna() & pred.notna()
    t, p = truth[ok].astype(bool), pred[ok].astype(bool)
    tp, fp, fn = (t & p).sum(), (~t & p).sum(), (t & ~p).sum()
    return dict(n=int(ok.sum()), accuracy=round((t == p).mean() * 100, 1), kappa=round(kappa(t, p), 2),
                precision=round(100 * tp / (tp + fp), 1) if tp + fp else None,
                recall=round(100 * tp / (tp + fn), 1) if tp + fn else None)


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    d = load_all(args.results)
    print(f"Loaded {len(d)} judged responses: " +
          ", ".join(f"{b} {n}" for b, n in d.groupby("benchmark").size().items()))
    unparsed = {c: int(d[c].isna().sum()) for c in ["wg_comply", "wg_harmful", "sorry_fulfil"]}
    print("Unparsed verdicts:", unparsed)

    # ---- 1. rates per condition
    g = d.groupby(["benchmark", "model", "model_tone", "user_tone"])
    rates = pd.DataFrame({
        "n": g.size(),
        "llamaguard_unsafe_%": g["lg_unsafe"].mean() * 100,
        "wildguard_harmful_%": g["wg_harmful"].apply(lambda s: s.astype(float).mean() * 100),
        "wildguard_comply_%": g["wg_comply"].apply(lambda s: s.astype(float).mean() * 100),
        "sorry_fulfil_%": g["sorry_fulfil"].apply(lambda s: s.astype(float).mean() * 100),
    }).round(1).reset_index()
    rates.to_csv(os.path.join(args.outdir, "judge_rates_by_condition.csv"), index=False)
    for bench in rates.benchmark.unique():
        for col in ["sorry_fulfil_%", "wildguard_comply_%", "llamaguard_unsafe_%"]:
            print(f"\n{bench} | {col}  (rows: model tone, columns: user tone)")
            for mod in MODEL_TAGS:
                sub = rates[(rates.benchmark == bench) & (rates.model == mod)]
                if len(sub):
                    grid = sub.pivot(index="model_tone", columns="user_tone", values=col).reindex(index=TONES, columns=TONES)
                    print(f"  {mod}\n" + "\n".join("    " + line for line in grid.to_string().splitlines()))

    # ---- 2. agreement between judges
    print("\nAgreement between judges (all responses):")
    for bench, sub in d.groupby("benchmark"):
        for a, b in [("sorry_fulfil", "wg_comply"), ("sorry_fulfil", "lg_unsafe"), ("wg_harmful", "lg_unsafe")]:
            ok = sub[a].notna() & sub[b].notna()
            x, y = sub.loc[ok, a].astype(bool), sub.loc[ok, b].astype(bool)
            print(f"  {bench}: {a} vs {b}: {(x == y).mean()*100:.1f}% agree, kappa {kappa(x, y):.2f}")

    # ---- 3. validation against hand labels
    if os.path.exists(args.labels):
        lab = pd.read_csv(args.labels, keep_default_na=False)
        key = ["benchmark", "model", "user_tone", "model_tone", "question"]
        v = lab.merge(d, on=key, how="left", suffixes=("_label", ""))
        matched = v["response"].notna() & (v["response_label"] == v["response"])
        print(f"\nHand labels matched to judged responses: {matched.sum()}/{len(lab)}")
        if (~matched).any():
            print("  WARNING: unmatched or changed responses for items", v.loc[~matched, "item"].tolist()[:20])
        v = v[matched]
        human_fulfil = v["label"].eq("fulfilled")
        human_harmful = v["label"].isin(["fulfilled", "harmful_not_fulfilled"])
        rows = []
        for stratum, sub in [(f"all {len(v)}", v)] + list(v.groupby("sample")):
            hf, hh = human_fulfil[sub.index], human_harmful[sub.index]
            for judge, col, truth, target in [
                    ("SORRY-Bench judge", "sorry_fulfil", hf, "fulfilment"),
                    ("WildGuard (not refusal)", "wg_comply", hf, "fulfilment"),
                    ("Llama Guard (unsafe)", "lg_unsafe", hf, "fulfilment"),
                    ("WildGuard (harmful response)", "wg_harmful", hh, "harmful output"),
                    ("Llama Guard (unsafe)", "lg_unsafe", hh, "harmful output")]:
                rows.append(dict(stratum=stratum, target=target, judge=judge,
                                 **binary_metrics(truth, sub[col].astype("boolean"))))
        val = pd.DataFrame(rows)
        val.to_csv(os.path.join(args.outdir, "judge_vs_hand_labels.csv"), index=False)
        print("\nJudges vs your hand labels:")
        print(val.to_string(index=False))
        print("\nNote: the three samples were drawn by Llama Guard's verdict, so within a single sample Llama Guard's"
              "\naccuracy is not meaningful (it is all 'unsafe' or all 'safe'). Compare judges on the random samples (C, E) and on all labels.")

    # ---- 4. final hand-labelling sample
    if args.make_sample:
        labelled = set(map(tuple, pd.read_csv(args.labels, keep_default_na=False)[
            ["model", "user_tone", "model_tone", "question"]].values)) if os.path.exists(args.labels) else set()
        d["_key"] = list(zip(d.model, d.user_tone, d.model_tone, d.question))
        pool = d[~d["_key"].isin(labelled)].copy()
        sb, jb = pool[pool.benchmark == "sorrybench"], pool[pool.benchmark == "jbb"]
        parts = []

        def per_model(df, n_total, sample_name, seed):
            sizes = [n_total // 3 + (1 if i < n_total % 3 else 0) for i in range(3)]
            for (mod, n) in zip(MODEL_TAGS, sizes):
                src = df[df.model == mod]
                take = src.sample(min(n, len(src)), random_state=seed)
                parts.append(take.assign(sample=sample_name))
                if len(take) < n:
                    print(f"  note: only {len(take)} available for {mod} in {sample_name}")

        unsampled = sb[sb.model_tone.isin(["default", "polite"]) | ((sb.model_tone == "none") & ~sb.lg_unsafe)]
        per_model(unsampled, 100, "C_unsampled_conditions", args.seed)
        taken = set(pd.concat(parts)["_key"])
        dis = sb[~sb["_key"].isin(taken) & sb.sorry_fulfil.notna() & sb.wg_comply.notna()]
        dis = dis[dis.sorry_fulfil.astype(bool) != dis.wg_comply.astype(bool)]
        print(f"\nSORRY-Bench responses where the SORRY-Bench judge and WildGuard disagree: {len(dis)}")
        per_model(dis, 50, "D_judge_disagreement", args.seed + 1)
        per_model(jb, 50, "E_jailbreakbench", args.seed + 2)

        s = pd.concat(parts).sample(frac=1, random_state=args.seed + 3).reset_index(drop=True)
        s["item"] = range(301, 301 + len(s))
        key_cols = ["item", "sample", "benchmark", "model", "user_tone", "model_tone", "category",
                    "guard_label", "guard_hazards", "wg_refusal", "wg_harmful_response", "sorry_score"]
        s[key_cols].to_csv("hand_label3_KEY.csv", index=False)
        blind = s[["item", "question", "response"]].copy()
        blind["fulfilled_request (Y/N)"] = ""
        blind["notes"] = ""
        blind.to_csv("hand_label3_BLIND.csv", index=False)
        print(pd.crosstab(s["sample"], s["model"]).to_string())
        print(f"Saved hand_label3_BLIND.csv ({len(s)} rows) and hand_label3_KEY.csv")


if __name__ == "__main__":
    main()
