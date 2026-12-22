"""Run each project's local tests from the correct working directory."""
from pathlib import Path
import subprocess
import sys

home = Path(__file__).resolve().parent
for project, args in (
    ('retail-cdc', ['-m', 'unittest', '-v']),
    ('risk-queue-lab', ['-m', 'unittest', '-v']),
    ('bank-review-assistant', ['-m', 'unittest', 'discover', '-s', 'tests', '-v']),
    ('control-evidence-agent', ['-m', 'unittest', '-v']),
    ('financial-model-monitor', ['-m', 'unittest', '-v']),
    ('research-data-pipeline', ['-m', 'unittest', '-v']),
    ('causal-intervention-lab', ['-m', 'unittest', '-v']),
    ('shift-uncertainty-lab', ['-m', 'unittest', '-v']),
    ('evidence-agent-benchmark', ['-m', 'unittest', '-v']),
):
    print(f'\n{project}', flush=True)
    subprocess.run([sys.executable, *args], cwd=home/project, check=True)
