"""Reproducible, offline study of risk prediction sets under synthetic drift."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING
import json
import math
import random
from pathlib import Path
from statistics import mean


@dataclass(frozen=True)
class Event:
    event_id: str
    event_month: int
    label_available_month: int
    amount_z: float
    velocity_z: float
    channel: int
    label: int

    @property
    def features(self):
        return (1.0, self.amount_z, self.velocity_z, float(self.channel))


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))


def synthetic_events(seed: int, n_per_month: int) -> list[Event]:
    """Months 0–9 stable, 10–14 shifted, 15–16 stress; all rows fictional."""
    if n_per_month < 1:
        raise ValueError("n_per_month must be positive")
    rng = random.Random(seed)
    rows = []
    for month in range(17):
        for i in range(n_per_month):
            g = int(rng.random() < (0.25 if month < 10 else 0.60))
            a = rng.gauss(0 if month < 10 else -0.5, 1)
            v = rng.gauss(0 if month < 10 else 0.3, 1)
            if month < 10:
                z = -2.0 + 1.0*a + 0.85*v + 0.3*g
            elif month < 15:
                z = -0.95 + 0.35*a + 0.35*v + 1.15*g
            else:
                z = -0.5 - 0.3*a + 0.15*v + 1.4*g
            label = int(rng.random() < sigmoid(z))
            rows.append(Event(f"{month:02d}-{i:05d}", month, month + 1, a, v, g, label))
    return rows


def months(rows, start: int, end: int):
    return [r for r in rows if start <= r.event_month <= end]


def check_available(rows, as_of_month: int):
    if not rows:
        raise ValueError("No historical labels")
    if len({r.event_id for r in rows}) != len(rows):
        raise ValueError("Duplicate event")
    if any(r.event_month >= as_of_month or
           r.label_available_month <= r.event_month or
           r.label_available_month >= as_of_month for r in rows):
        raise ValueError("Future or unavailable label")
    if any(r.label not in (0, 1) for r in rows):
        raise ValueError("Invalid binary label")


def probability(weights, row: Event) -> float:
    return sigmoid(sum(w*x for w, x in zip(weights, row.features)))


def fit(rows, as_of_month: int, iterations=220):
    """Fixed ridge logistic model, deterministic batch gradient descent."""
    check_available(rows, as_of_month)
    if {r.label for r in rows} != {0, 1}:
        raise ValueError("Both classes required for training")
    weights = [0.0]*4
    examples = [(r.features, r.label) for r in rows]
    for _ in range(iterations):
        grads = [0.0]*4
        for features, label in examples:
            error = sigmoid(sum(w*x for w,x in zip(weights,features))) - label
            for j, x in enumerate(features):
                grads[j] += error*x
        for j in range(4):
            ridge = 0.01 * weights[j] if j else 0.0
            weights[j] -= 0.4 * (grads[j]/len(rows) + ridge)
    return tuple(weights)


def nonconformity(prob: float, y: int) -> float:
    if not 0 <= prob <= 1 or y not in (0, 1):
        raise ValueError("Invalid probability or class")
    return 1.0-prob if y == 1 else prob


def conformal_quantile(scores, alpha: float) -> float:
    """Order statistic ceil((n+1)*(1-alpha)); full set if rank exceeds n."""
    scores = sorted(scores)
    if not scores or not 0 < alpha < 1 or any(not 0 <= s <= 1 for s in scores):
        raise ValueError("Calibration requires valid scores and 0 < alpha < 1")
    rank = int(((len(scores)+1)*(1-Decimal(str(alpha)))).to_integral_value(rounding=ROUND_CEILING))
    return scores[rank-1] if rank <= len(scores) else 1.0


def calibrate(weights, rows, train_rows, as_of_month: int, alpha: float):
    check_available(rows, as_of_month)
    if {r.event_id for r in rows} & {r.event_id for r in train_rows}:
        raise ValueError("Fit/calibration leakage")
    if min(r.event_month for r in rows) <= max(r.event_month for r in train_rows):
        raise ValueError("Calibration must follow training chronologically")
    return conformal_quantile([nonconformity(probability(weights, r), r.label)
                              for r in rows], alpha)


def prediction_set(p: float, q: float) -> frozenset[int]:
    if not 0 <= q <= 1:
        raise ValueError("Invalid threshold")
    return frozenset(y for y in (0, 1) if nonconformity(p, y) <= q)


def posterior_set(p: float, target: float) -> frozenset[int]:
    """Heuristic baseline: smallest set reaching model-estimated mass."""
    if not 0 <= p <= 1 or not 0 < target < 1:
        raise ValueError("Invalid probability or target")
    best = int(p >= 0.5)
    return frozenset([best]) if max(p, 1-p) >= target else frozenset([0, 1])


def wilson(success: int, n: int):
    if not n:
        return None
    z = 1.959963984540054
    phat = success/n
    den = 1+z*z/n
    center = (phat + z*z/(2*n))/den
    half = z*math.sqrt(phat*(1-phat)/n + z*z/(4*n*n))/den
    return [round(max(0, center-half), 6), round(min(1, center+half), 6)]


def coverage_summary(pairs):
    n = len(pairs)
    if not n:
        return None
    hits = sum(r.label in labels for r, labels in pairs)
    singleton = [(r, labels) for r, labels in pairs if len(labels) == 1]
    return {
        "n": n,
        "covered": hits,
        "coverage": round(hits/n, 6),
        "wilson_95": wilson(hits, n),
        "mean_set_size": round(mean(len(s) for _,s in pairs), 6),
        "ambiguous_rate": round(sum(len(s)==2 for _,s in pairs)/n,6),
        "empty_rate": round(sum(not s for _,s in pairs)/n,6),
        "singleton_rate": round(len(singleton)/n,6),
        "singleton_error": round(sum(r.label not in s for r,s in singleton)/len(singleton),6)
                           if singleton else None,
    }


def assess(rows, probabilities, selector):
    pairs = [(r, selector(p)) for r,p in zip(rows, probabilities, strict=True)]
    return {
        **coverage_summary(pairs),
        "by_class": {str(y): coverage_summary([(r,s) for r,s in pairs if r.label==y])
                     for y in (0,1)},
        "by_channel": {str(g): coverage_summary([(r,s) for r,s in pairs if r.channel==g])
                       for g in (0,1)},
    }


def probability_metrics(rows, probs):
    ys = [r.label for r in rows]
    fixed_bins = [[] for _ in range(10)]
    for p,y in zip(probs,ys,strict=True):
        fixed_bins[min(int(10*p),9)].append((p,y))
    bins = [{"bin":i, "n":len(b), "mean_score":round(mean(p for p,_ in b),6),
             "event_rate":round(mean(y for _,y in b),6)}
            for i,b in enumerate(fixed_bins) if b]
    ece = sum(len(b)/len(rows)*abs(mean(p for p,_ in b)-mean(y for _,y in b))
              for b in fixed_bins if b)
    return {
        "mean_score":round(mean(probs),6), "event_rate":round(mean(ys),6),
        "brier":round(mean((p-y)**2 for p,y in zip(probs,ys,strict=True)),6),
        "ece_10_equal_width":round(ece,6), "reliability_bins":bins,
    }


def experiment(seed=17, n_per_month=400, alpha=0.1):
    rows = synthetic_events(seed, n_per_month)
    train = months(rows,0,4)
    old_cal = months(rows,6,7)
    recent_cal = months(rows,10,11)
    weights = fit(train,as_of_month=6)
    old_q = calibrate(weights,old_cal,train,as_of_month=9,alpha=alpha)
    recent_q = calibrate(weights,recent_cal,train,as_of_month=13,alpha=alpha)
    report = {
        "seed":seed, "n_per_month":n_per_month, "nominal_coverage":1-alpha,
        "model_weights":list(weights),
        "train_months":[0,4], "train_n":len(train),
        "calibration":{
            "original":{"months":[6,7],"as_of_month":9,"n":len(old_cal),"q":old_q},
            "recent":{"months":[10,11],"as_of_month":13,"n":len(recent_cal),"q":recent_q},
        },
        "periods":{},
    }
    for name,start,end in (("stable",9,9), ("shift_onset",10,11),
                           ("shift_after_recalibration",13,14), ("second_shift",15,16)):
        test = months(rows,start,end)
        # Recalibration used only AFTER the delayed labels exist.
        if start >= 13:
            check_available(recent_cal,start)
            if {r.event_id for r in test} & {r.event_id for r in recent_cal}:
                raise ValueError("Calibration/test leakage")
        check_available(old_cal,start)
        if {r.event_id for r in test} & {r.event_id for r in old_cal + train}:
            raise ValueError("Training/test or calibration/test leakage")
        ps = [probability(weights,r) for r in test]
        methods = {
            "argmax":assess(test,ps,lambda p:frozenset([int(p>=0.5)])),
            "posterior_mass":assess(test,ps,lambda p:posterior_set(p,1-alpha)),
            "stale_conformal":assess(test,ps,lambda p:prediction_set(p,old_q)),
        }
        if start>=13:
            methods["recent_conformal"] = assess(test,ps,lambda p:prediction_set(p,recent_q))
        report["periods"][name] = {
            "months":[start,end], "n":len(test),
            "probability_metrics":probability_metrics(test,ps), "methods":methods,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=17)
    parser.add_argument("--n-per-month",type=int,default=400)
    parser.add_argument("--alpha",type=float,default=0.10)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    if args.n_per_month<20:
        parser.error("--n-per-month must be at least 20 for this demonstration")
    if not 0<args.alpha<1:
        parser.error("--alpha must be between 0 and 1")
    result=json.dumps(experiment(args.seed,args.n_per_month,args.alpha),indent=2,allow_nan=False)+"\n"
    if args.output:
        args.output.write_text(result,encoding="utf-8")
    else:
        print(result,end="")


if __name__ == "__main__":
    main()
