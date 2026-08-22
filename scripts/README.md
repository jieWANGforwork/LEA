# Scripts

The repository provides a shell runner and a project validation script.

```text
scripts/run_python.sh
scripts/validate_project.py
```

Usage:

```bash
bash scripts/run_python.sh <python-script> [arguments]
```

Example:

```bash
bash scripts/run_python.sh code/formal_training/sasrec/sa2c/leasr.py
```

Validate the organized project before experiments:

```bash
bash scripts/run_python.sh scripts/validate_project.py
```

What it does:

- resolves the repository root,
- exports `PYTHONPATH=<repo>/utilities:<repo>:$PYTHONPATH`,
- defaults `WANDB_MODE=disabled`,
- runs the requested Python script from the repository root.

`validate_project.py` checks the required repository layout, active Industry data/artifact dimensions, LLM symlinks, Python syntax, and public English documentation. It reports the optional Industry `LLM_State_test_data.pkl` cache when it is absent.

Most research scripts still use class-level `Args` defaults rather than a unified argument parser. Before a long run, inspect the `Args` class in the target script and align it with `config/industry_default.yaml`.
