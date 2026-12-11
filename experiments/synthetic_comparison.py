"""Synthetic-only comparison; outputs are not clinical or original Paper 8 results.

Validation selects reporting thresholds; a disjoint synthetic test set is used
for aggregate evaluation. A single fixed prediction is shared by all policies.
No model training, no neurological claim, no DFEW/IDRiD records.
"""
import argparse
import csv
import json
import math
import random
import hashlib
from dataclasses import replace
from pathlib import Path
from statistics import mean
from reference.cesmef_reference import Source, compute

SEED = 8112026
POLICIES = ("availability", "reliability", "EC", "conflict", "SES")


def generate_cases(n, seed):
    rng = random.Random(seed)
    result = []
    for case_id in range(n):
        truth = rng.randint(0, 1)  # intentionally generated synthetic binary reference
        case_noise = rng.random() * 0.28
        missingness = rng.choice((0.05, 0.2, 0.45, 0.7))
        sources = []
        for m, name in enumerate(("SYN_A", "SYN_B", "SYN_C")):
            available = int(rng.random() > missingness)
            quality = rng.uniform(0.5, 1.0)
            reliability = rng.uniform(0.55, 0.98)
            ood = rng.uniform(0.0, 0.40)
            age = rng.uniform(0.0, 0.2)
            # Some sources are independent, others experience controlled corruption.
            corrupt = rng.random() < (0.04 + case_noise + (1.0 - reliability)*0.20)
            sign = 1 if truth else -1
            strength = rng.uniform(0.1, 0.5) * quality
            p = 0.5 + (sign * strength * (-1 if corrupt else 1))
            p = min(.995, max(.005, p + rng.uniform(-0.09, 0.09)))
            # One source may be inadmissible for this synthetic target.
            admissibility = 0.0 if (m == 2 and rng.random() < 0.2) else 1.0
            sources.append(Source(name, available, admissibility, quality,
                                  reliability, ood, age, p))
        result.append((case_id, truth, tuple(sources)))
    return result


def scores(sources, r):
    active = [s for s, w in zip(sources, r.weights) if w > 0]
    return {
        "availability": r.active_count / len(sources),
        "reliability": mean(s.reliability * s.quality for s in active) if active else 0.0,
        "EC": r.ec,
        "conflict": (1.0-r.conflict) if r.conflict_estimable else 0.0,
        "SES": r.ses,
    }


def rank_score(row, policy):
    # Deterministic outcome-blind tie break to avoid discrete-score coverage jumps.
    raw = hashlib.sha256(f"{SEED}-{policy}-{row['case_id']}".encode()).digest()
    tie = int.from_bytes(raw[:8], "big") / 2**64
    return row["scores"][policy] + (1e-9 * tie)


def threshold(validation, policy, coverage):
    # Validation only, with a deterministic tie break independent of labels.
    values = sorted((rank_score(row, policy) for row in validation), reverse=True)
    idx = max(0, min(len(values)-1, math.ceil(len(values)*coverage)-1))
    return values[idx]


def evaluate(rows, policy, cut):
    keep = [r for r in rows if rank_score(r, policy) >= cut]
    n = len(keep)
    if not n:
        return {"retained":0, "coverage":0.0, "accuracy":None,"brier":None,
                "high_confidence_error_rate":None}
    correct = [int((r["prediction"] >= 0.5) == r["truth"]) for r in keep]
    brier = [(r["prediction"] - r["truth"])**2 for r in keep]
    hc = [int(((r["prediction"] >= 0.8 or r["prediction"] <= 0.2) and
               ((r["prediction"] >= 0.5) != r["truth"]))) for r in keep]
    return {"retained":n, "coverage":n/len(rows),"accuracy":mean(correct),
            "brier":mean(brier),"high_confidence_error_rate":mean(hc)}


def make_rows(cases, delta=1.0, alpha_q=1.0, alpha_r=1.0,
              alpha_o=1.0, temporal_penalty=1.0, no_admissibility=False):
    records=[]
    for cid, truth, sources in cases:
        use = tuple(replace(s,admissibility=1.0) for s in sources) if no_admissibility else sources
        r=compute(use,delta=delta,alpha_q=alpha_q,alpha_r=alpha_r,
                  alpha_o=alpha_o,temporal_penalty=temporal_penalty)
        records.append({"case_id":cid,"truth":truth,"prediction":r.prediction,
                        "scores":scores(use,r),"ec":r.ec,"ses":r.ses,
                        "conflict":r.conflict,"uncertainty":r.uncertainty})
    return records


def write_csv(path, rows):
    if not rows:return
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)


def run(output):
    output.mkdir(parents=True,exist_ok=True)
    val_cases=generate_cases(650,SEED)
    test_cases=generate_cases(1300,SEED+1)
    val=make_rows(val_cases); test=make_rows(test_cases)
    comparisons=[]
    for policy in POLICIES:
        for target in (.90,.70,.50):
            cut=threshold(val,policy,target)
            comparisons.append({"policy":policy,"target_validation_coverage":target,
                                "validation_threshold":format(cut,".12g"),
                                **evaluate(test,policy,cut)})
    write_csv(output/"synthetic_baseline_comparison.csv",comparisons)
    # Reference-model sensitivities: same fixed synthetic inputs in each run.
    ablations=(
        ("full",{}),
        ("delta_zero_no_conflict_discount",{"delta":0.0}),
        ("quality_gate_neutral",{"alpha_q":0.0}),
        ("reliability_gate_neutral",{"alpha_r":0.0}),
        ("ood_penalty_neutral",{"alpha_o":0.0}),
        ("temporal_penalty_neutral",{"temporal_penalty":0.0}),
        ("no_admissibility",{"no_admissibility":True}),
        ("delta_0_5",{"delta":0.5}),
        ("delta_2",{"delta":2.0}),
    )
    summary=[]
    for name, cfg in ablations:
        rows=make_rows(test_cases,**cfg)
        summary.append({"configuration":name,
                        "mean_EC":round(mean(x["ec"] for x in rows),6),
                        "mean_SES":round(mean(x["ses"] for x in rows),6),
                        "mean_conflict":round(mean(x["conflict"] for x in rows),6),
                        "mean_illustrative_uncertainty":round(mean(x["uncertainty"] for x in rows),6),
                        "mean_Brier_fixed_local_prediction":round(mean((x["prediction"]-x["truth"])**2 for x in rows),6)})
    write_csv(output/"synthetic_ablation_sensitivity.csv",summary)
    metadata={"synthetic_only":True,"not_paper8_original_results":True,
              "not_neurological_patient_data":True,"seed":SEED,
              "validation_cases":len(val),"test_cases":len(test),
              "reporting_scores":list(POLICIES),
              "reference_prediction":"normalized weighted average of synthetic local probabilities; not trained CES-MEF evidential head",
              "design_note":"simulated ground-truth labels are generated independently of SES and reporting thresholds; scenario distributions are illustrative and can still favor particular metrics",
              "interpretation":"descriptive synthetic method comparison only; cannot establish clinical or patient-level superiority"}
    (output/"run_metadata.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    print("Wrote synthetic results to",output)
    print("Synthetic-only demonstration, not original Paper 8 numerical evidence.")

if __name__ == "__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",default="outputs")
    a=p.parse_args();run(Path(a.output))
