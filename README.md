# Data engineering • banking AI • financial analytics • university research

Six AI-assisted, runnable portfolio prototypes, with fictional data, local tests and explicit analytical limitations. No bank, customer, employer or university data is included. These are demonstrations rather than production deployments or past client work.

**[Download the complete portfolio (six projects)](Retail_and_Banking_Portfolio_v2.zip)** — includes the original directory layout, source, fixtures, READMEs and test runner.

| Project | Technical focus | Download |
| --- | --- | --- |
| Retail CDC Reconciliation Lab | SQL + Python, idempotency, effective/known time, audit reconciliation | [Project ZIP](retail-cdc.zip) |
| Risk Queue Replay Lab | Point-in-time ML features, out-of-time comparison, fixed-capacity fraud queue | [Project ZIP](risk-queue-lab.zip) |
| Bank Review Evidence Assistant | Evidence retrieval, dated citations, abstention, optional local model ranker | [Project ZIP](bank-review-assistant.zip) |
| Control Evidence Agent | Symbolic AI, effective-dated control evidence, missing/conflicting observations and human sign-off | [Project ZIP](control-evidence-agent.zip) |
| Financial Model Monitor | Time-aware Brier loss, calibration, delayed labels and drift diagnostics | [Project ZIP](financial-model-monitor.zip) |
| University Research Data Pipeline | Versioned schema, reproducibility, input SHA-256, data quality and missingness | [Project ZIP](research-data-pipeline.zip) |

## Start here

- Data engineering / reporting: Retail CDC. Replay a synthetic correction and explain why totals change without double-counting.
- Banking AI / fraud: Risk Queue Replay, then the evidence assistant and control agent. Neither agent executes banking actions.
- Financial analytics: monitor an already scored forecasting model against a fixed baseline as delayed labels become visible. Synthetic results are not investment or deployment recommendations.
- Research data programming: regenerate a descriptive analysis from a synthetic study extract using a versioned contract and missing-data checks.

## Reproduce the results

Download and extract the complete v2 ZIP. Use Python 3.10+ and SQLite 3.25+; the default demos have no third-party requirements. From the extracted root:

```bash
python3 check.py
```

All 36 local tests passed when the archive was built. Each project README describes its CLI, example and limitations. The optional local model in the evidence assistant is not needed for the default tests.
