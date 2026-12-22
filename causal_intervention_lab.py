"""Cross-fitted estimators for a fictional financial intervention experiment."""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics as st
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Observation:
    risk: int
    activity: float
    tenure: float
    treated: int
    loss: float


def logistic(x):
    return 1 / (1 + math.exp(-max(-40., min(40., x))))


def generate(n=6000, seed=42, strength=1., hidden=0.):
    """Return observed records and separate *simulation-only* counterfactual truth."""
    if n < 100:
        raise ValueError("At least 100 records required")
    if strength <= 0 or hidden < 0:
        raise ValueError("strength must be positive and hidden nonnegative")
    rng = random.Random(seed)
    rows, oracle = [], []
    for _ in range(n):
        risk = int(rng.random() < .35)
        activity = rng.uniform(-1., 1.)
        tenure = rng.uniform(-1., 1.)
        u = rng.gauss(0, 1)
        p = logistic(-.65 + strength*(1.9*risk + 1.1*activity - .7*tenure) + hidden*u)
        a = int(rng.random() < p)
        # Net financial loss index, arbitrary synthetic monetary units.
        # Lower is better; treatment effect positive in low-risk, negative in high-risk.
        tau = 3. - 19.*risk + 2.*activity
        y0 = 35. + 22.*risk + 10.*activity - 8.*tenure + 12.*hidden*u + rng.gauss(0, 9)
        rows.append(Observation(risk, activity, tenure, a, y0 + a*tau))
        oracle.append(tau)
    return rows, oracle


def features(row, correct=True):
    return (1., float(row.risk), row.activity, row.tenure) if correct else (1.,)


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def solve(a, b):
    """Small dense linear system with partial pivoting."""
    m = [list(row) + [v] for row, v in zip(a, b)]
    d = len(b)
    for k in range(d):
        pivot = max(range(k, d), key=lambda j: abs(m[j][k]))
        m[k], m[pivot] = m[pivot], m[k]
        if abs(m[k][k]) < 1e-10:
            raise ValueError("Singular nuisance model")
        scale = m[k][k]
        m[k] = [v / scale for v in m[k]]
        for j in range(d):
            if j != k:
                scale = m[j][k]
                m[j] = [v - scale*w for v, w in zip(m[j], m[k])]
    return [r[-1] for r in m]


def crossproducts(xs, ws, zs):
    d = len(xs[0])
    h = [[0.] * d for _ in range(d)]
    g = [0.] * d
    for x, w, z in zip(xs, ws, zs):
        for i in range(d):
            g[i] += x[i]*z
            for j in range(d):
                h[i][j] += w*x[i]*x[j]
    return h, g


def linear(xs, ys):
    h, g = crossproducts(xs, [1.] * len(xs), ys)
    return solve(h, g)


def propensity(xs, ys):
    beta = [0.] * len(xs[0])
    for _ in range(60):
        prob = [logistic(dot(x, beta)) for x in xs]
        w = [max(1e-12, p*(1-p)) for p in prob]
        h, g = crossproducts(xs, w, [y-p for y, p in zip(ys, prob)])
        delta = solve(h, g)
        beta = [a+b for a, b in zip(beta, delta)]
        if max(map(abs, delta)) < 1e-8:
            return beta
    raise ValueError("Propensity model failed to converge")


def fit_predict(train, holdout, p_correct=True, y_correct=True):
    """Nuisance fits use only training observations; held-out treatment/loss ignored."""
    if len({r.treated for r in train}) != 2:
        raise ValueError("Training fold has only one treatment arm")
    b = propensity([features(r, p_correct) for r in train], [r.treated for r in train])
    outcomes = []
    for a in (0, 1):
        arm = [r for r in train if r.treated == a]
        outcomes.append(linear([features(r, y_correct) for r in arm], [r.loss for r in arm]))
    return [(logistic(dot(features(r, p_correct), b)),
             dot(features(r, y_correct), outcomes[0]),
             dot(features(r, y_correct), outcomes[1])) for r in holdout]


def crossfit(rows, folds=5, seed=2026, p_correct=True, y_correct=True):
    if not 2 <= folds <= len(rows):
        raise ValueError("Invalid folds")
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    predictions = [None] * len(rows)
    for k in range(folds):
        holdout = idx[k::folds]
        test_set = set(holdout)
        train = [rows[i] for i in idx if i not in test_set]
        for i, pred in zip(holdout, fit_predict(train, [rows[i] for i in holdout], p_correct, y_correct)):
            predictions[i] = pred
    return predictions


def summarise(scores):
    avg = st.mean(scores)
    se = st.stdev(scores)/math.sqrt(len(scores))
    return dict(estimate=avg, standard_error=se, ci95=[avg-1.96*se, avg+1.96*se], n=len(scores))


def diagnostics(rows, predictions, clip):
    ps = [p for p, _, _ in predictions]
    weights = [r.treated/max(clip, min(1-clip, p))+(1-r.treated)/(1-max(clip,min(1-clip,p))) for r,p in zip(rows,ps)]
    def ess(arm):
        w = [x for x,r in zip(weights,rows) if r.treated==arm]
        return sum(w)**2/sum(x*x for x in w)
    return dict(min_propensity=min(ps), max_propensity=max(ps),
                outside_05_95=sum(p < .05 or p > .95 for p in ps)/len(ps),
                clipping_fraction=sum(p < clip or p > 1-clip for p in ps)/len(ps),
                max_weight=max(weights), treated_ess=ess(1), control_ess=ess(0),
                n_treated=sum(r.treated for r in rows), n_control=sum(1-r.treated for r in rows))


def evaluate(rows, predictions, clip=.01):
    if not 0 < clip < .5:
        raise ValueError("clip must be in (0, 0.5)")
    scores, ipw, regression = [], [], []
    for row, (p, m0, m1) in zip(rows, predictions, strict=True):
        p = max(clip, min(1-clip, p))
        a, y = row.treated, row.loss
        scores.append(m1-m0+a*(y-m1)/p-(1-a)*(y-m0)/(1-p))
        ipw.append(a*y/p-(1-a)*y/(1-p))
        regression.append(m1-m0)
    naive = st.mean(r.loss for r in rows if r.treated) - st.mean(r.loss for r in rows if not r.treated)
    group = {str(risk): summarise([s for r,s in zip(rows,scores) if r.risk==risk]) for risk in (0,1)}
    return dict(naive=naive, ipw=st.mean(ipw), outcome_regression=st.mean(regression),
                aipw=summarise(scores), by_risk=group, overlap=diagnostics(rows,predictions,clip))


def scenario(n, seed, strength, hidden, p_correct=True, y_correct=True, clips=(.01,)):
    rows, oracle = generate(n, seed, strength, hidden)
    preds = crossfit(rows, p_correct=p_correct, y_correct=y_correct)
    return {str(clip): {"truth_sample_ate": st.mean(oracle),
                        "truth_population_ate": -3.65,
                        "truth_by_risk": {str(risk): st.mean([t for r,t in zip(rows,oracle) if r.risk==risk]) for risk in (0,1)},
                        **evaluate(rows, preds, clip)} for clip in clips}


def run(n, seed):
    return {"config": {"seed": seed, "n_per_scenario": n, "folds": 5,
                       "fold_seed": 2026, "outcome": "synthetic net loss index (lower is better)"},
            "baseline": scenario(n,seed,1.,0.),
            "propensity_misspecified": scenario(n,seed,1.,0.,p_correct=False),
            "outcome_misspecified": scenario(n,seed,1.,0.,y_correct=False),
            "both_misspecified": scenario(n,seed,1.,0.,p_correct=False,y_correct=False),
            "weak_overlap": scenario(n,seed,2.7,0.,clips=(.01,.05,.1)),
            "hidden_confounding": scenario(n,seed,1.,.85)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    payload = json.dumps(run(args.n,args.seed), indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
