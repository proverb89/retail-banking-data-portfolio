# Research experiments | v3

This research extension asks three distinct questions: whether observational data can identify intervention effects; whether predictive uncertainty remains reliable as the data distribution changes; and whether structured evidence roles can abstain safely. Each lab is a runnable, AI-assisted prototype using fictional data and explicitly specified simulation assumptions. None is a peer-reviewed study, production validation, university affiliation, or claim about any institution's results.

## 1 | Causal intervention lab

A synthetic financial intervention has different effects by baseline risk. Because assignment is confounded, a comparison of observed losses reverses the sign of the true average effect. Five-fold cross-fitting estimates nuisance models without the evaluated observation and combines them via augmented inverse-probability weighting (AIPW). The sensitivity grid varies nuisance specifications, propensity overlap and an omitted confounder.

| Scenario | True sample effect | Naive difference | AIPW |
|---|---:|---:|---:|
| Baseline | -3.666 | +5.493 | -3.563 |
| Propensity misspecified | -3.666 | +5.493 | -3.663 |
| Both nuisance models misspecified | -3.666 | +5.493 | +5.493 |
| Hidden confounding | -3.666 | +11.094 | +4.368 |

Negative reduces the synthetic loss index. The baseline approximate 95% interval is [-4.150, -2.975]; it is not a guarantee under misspecification, weak overlap, or unmeasured confounding. The lab reports subgroup effects, effective sample sizes and clipping sensitivity, rather than hiding these assumptions.

**Source preview:** [causal_intervention_lab.py](https://github.com/proverb89/retail-banking-data-portfolio/blob/main/causal_intervention_lab.py). Full CLI, tests, result JSON and cited methodology: [causal-intervention-lab.zip](causal-intervention-lab.zip).

## 2 | Shift & uncertainty lab

A frozen logistic model and split-conformal prediction sets are evaluated on ordered synthetic cohorts. Recalibration waits until the labels from an earlier period are available and evaluates on a later holdout. Nominal coverage does not automatically survive distribution shift.

| Period / method | Observed coverage |
|---|---:|
| Stable / original calibration | 91.75% |
| First shift / original calibration | 62.63% |
| Later holdout / original calibration | 65.38% |
| Later holdout / recent calibration | 92.25% |
| Second shift / recent calibration | 82.25% |

Recalibration on the shifted distribution increases mean prediction-set size on the later holdout from 1.106 to 1.731. This is the cost of more ambiguity, and stable positive-class coverage was only 55.22% despite acceptable aggregate coverage. The lab documents class coverage, score calibration, confidence intervals, temporal boundaries and exchangeability limitations.

**Source preview:** [shift_uncertainty_lab.py](https://github.com/proverb89/retail-banking-data-portfolio/blob/main/shift_uncertainty_lab.py). Full CLI, tests, result JSON and cited methodology: [shift-uncertainty-lab.zip](shift-uncertainty-lab.zip).

## 3 | Evidence agent benchmark

A deterministic provenance agent, scope/policy agent and semantic arbiter evaluate 1,020 synthetic evidence cases across three task types. This is a structured software-role experiment rather than a benchmark of language models. No agent ever executes a financial action.

| Method | Joint label + evidence exact | Determinate coverage | Adversarial false support |
|---|---:|---:|---:|
| Weak keyword | 47.06% | 70.59% | 75.00% |
| Scope only | 82.35% | 35.29% | 25.00% |
| Guarded | 94.12% | 23.53% | 8.33% |

Guarded false support was 0/660 for attacked cases with uncompromised issuers, but it incorrectly endorsed 60 cases with inaccurate trusted evidence. Integrity is not truth. The scenarios were designed alongside the safeguards and are not an independent LLM or adversarial holdout. Low coverage represents substantial manual-review work, not an unconditional improvement.

**Source preview:** [evidence_agent_benchmark.py](https://github.com/proverb89/retail-banking-data-portfolio/blob/main/evidence_agent_benchmark.py). Full CLI, tests, result JSON and cited methodology: [evidence-agent-benchmark.zip](evidence-agent-benchmark.zip).

## Reproduction

Download the full v3 bundle, extract it, and run `python3 check.py` using Python 3.10+ and SQLite 3.25+. Each project README contains its experiment command, actual metrics and primary paper references. All three new labs use the standard library only. The standalone source previews on GitHub are copies of the corresponding entry points in each project ZIP.
