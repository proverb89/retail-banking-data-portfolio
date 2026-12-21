# Data engineering and responsible AI portfolio

Three small, runnable projects built using fictional data. They show how to explain a change in a dashboard total, compare fraud review queues fairly, and give a bank analyst cited evidence without automating decisions.

| Project | Question it answers | How to start |
| --- | --- | --- |
| [Retail CDC Reconciliation Lab](retail-cdc/) | Why did yesterday's total change? | Read the quick start to ingest sample changes, replay them and compare two as-of reports. |
| [Risk Queue Replay Lab](risk-queue-lab/) | How do two risk rankings compare at equal review capacity? | Run `python3 lab.py --budget 60` inside the project. |
| [Bank Review Evidence Assistant](bank-review-assistant/) | Which policy checks can a human reviewer verify? | Run `python3 assistant.py --case duplicate` inside the project. Try the unknown case to see abstention. |

**Start with Retail CDC** for data engineering or reporting roles. It uses separate business-time and known-time cutoffs, idempotent event replay and an independent Python/SQL reconciliation. The activity is a local simulation; production retail systems need independently recorded arrival metadata and an external completeness check.

**Working on fraud analytics or AI?** The risk lab uses prior-only features, an out-of-time split and an explicit tie-break for equal review capacity. The assistant cites fictional, effective-dated evidence; its optional local model can reorder eligible references but cannot make a banking decision. The default example needs no credentials, model download or network connection.

## Run all tests

Python 3.10+ and SQLite 3.25+ are sufficient for the default demos. From the repository root:

```bash
python3 check.py
```

These are AI-assisted portfolio prototypes for review and discussion, not production deployments or past client work. No bank, customer, client or employer data is included. The scenarios and policies are fictional.
