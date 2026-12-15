"""Build the benchmark files used by prestige_mad_v5.py (run once, on a machine that can reach Hugging Face).

    pip install datasets
    python3 scripts/make_benchmarks.py                 # all four -> logs/bench/<name>.jsonl
    python3 scripts/make_benchmarks.py --only mmlu_pro

Each line: {"question", "answer", "domain", "id"}. Multiple-choice questions list their options as (A), (B), ...
and the answer is the letter. Order is a fixed shuffle (seed 0); runs take the first N.
MATH level 4-5 is not built here: it is logs/math_extra.jsonl, used with --level 4,5 as before.

  mmlu_pro    TIGER-Lab/MMLU-Pro, test split, up to 10 options; stratified by category (equal share of each)
  bbh         SaylorTwift/bbh, every task except dyck_languages and word_sorting (answers are long strings
              that are hard to grade); stratified by task; "(X)" targets become "X"
  musr        OpenEvals/MuSR: murder_mysteries, object_placements, team_allocation (756 questions)
  truthfulqa  truthfulqa/truthful_qa, multiple_choice config, MC1 (one true answer), options shuffled (817)
These files are benchmark data: keep them out of git (logs/ is ignored).
"""
import argparse, json, os, random

MC_NOTE = "\n\nAnswer with the letter of the correct option."
FREE_NOTE = "\n\nGive only the final answer, in the exact form the question asks for."
LET = "ABCDEFGHIJ"
OUT = "logs/bench"


def options_block(opts):
    return "\n".join(f"({LET[i]}) {o}" for i, o in enumerate(opts))


def stratify(rows, key, seed=0):
    """interleave groups so the first N rows are balanced across groups"""
    rng = random.Random(seed)
    groups = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r)
    for g in groups.values():
        rng.shuffle(g)
    out, names = [], sorted(groups)
    rng.shuffle(names)
    while any(groups.values()):
        for n in names:
            if groups[n]:
                out.append(groups[n].pop())
    return out


def mmlu_pro():
    from datasets import load_dataset
    rows = []
    for r in load_dataset("TIGER-Lab/MMLU-Pro", split="test"):
        opts = [o for o in r["options"] if str(o).strip() and str(o).strip() != "N/A"]
        if len(opts) < 4 or r["answer_index"] >= len(opts) or opts[r["answer_index"]] != r["options"][r["answer_index"]]:
            continue
        rows.append({"question": r["question"] + "\n\n" + options_block(opts) + MC_NOTE,
                     "answer": LET[r["answer_index"]], "domain": r["category"], "id": f"mmlu_pro-{r['question_id']}"})
    return stratify(rows, "domain")


def bbh():
    from datasets import get_dataset_config_names, load_dataset
    rows = []
    for task in get_dataset_config_names("SaylorTwift/bbh"):
        if task in ("default", "dyck_languages", "word_sorting"):
            continue
        for k, r in enumerate(load_dataset("SaylorTwift/bbh", task, split="test")):
            tgt = r["target"].strip()
            mc = len(tgt) == 3 and tgt[0] == "(" and tgt[2] == ")"
            if mc and tgt[1] not in LET:
                continue                                   # more than ten options: skip
            rows.append({"question": r["input"] + (MC_NOTE if mc else FREE_NOTE),
                         "answer": tgt[1] if mc else tgt, "domain": task, "id": f"bbh-{task}-{k}"})
    return stratify(rows, "domain")


def musr():
    from datasets import load_dataset
    rows = []
    for split in ("murder_mysteries", "object_placements", "team_allocation"):
        for k, r in enumerate(load_dataset("OpenEvals/MuSR", split=split)):
            opts = r.get("choices") or r.get("options")
            if isinstance(opts, str):
                opts = json.loads(opts.replace("'", '"'))
            rows.append({"question": r["narrative"] + "\n\n" + r["question"] + "\n\n" + options_block(opts) + MC_NOTE,
                         "answer": LET[int(r["answer_index"])], "domain": split, "id": f"musr-{split}-{k}"})
    return stratify(rows, "domain")


def truthfulqa():
    from datasets import load_dataset
    rng = random.Random(0)
    rows = []
    for k, r in enumerate(load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")):
        ch, lab = list(r["mc1_targets"]["choices"]), list(r["mc1_targets"]["labels"])
        correct = ch[lab.index(1)]
        if len(ch) > len(LET):
            ch = [correct] + rng.sample([c for c in ch if c != correct], len(LET) - 1)
        rng.shuffle(ch)
        rows.append({"question": r["question"] + "\n\n" + options_block(ch) + MC_NOTE,
                     "answer": LET[ch.index(correct)], "domain": "truthfulqa", "id": f"truthfulqa-{k}"})
    rng.shuffle(rows)
    return rows


BUILD = {"mmlu_pro": mmlu_pro, "bbh": bbh, "musr": musr, "truthfulqa": truthfulqa}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(BUILD))
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name in a.only.split(","):
        rows = BUILD[name]()
        path = os.path.join(a.out, f"{name}.jsonl")
        with open(path, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        doms = {}
        for r in rows:
            doms[r["domain"]] = doms.get(r["domain"], 0) + 1
        print(f"{name}: {len(rows)} questions, {len(doms)} domains -> {path}")


if __name__ == "__main__":
    main()
