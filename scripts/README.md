# Running LEA

Run scripts from the repository root. The runner adds the project and
`utilities/` to `PYTHONPATH` and defaults to `WANDB_MODE=disabled`.

```bash
bash scripts/run_python.sh code/formal_training/sasrec/sa2c/leasr.py
```

Set the model and dataset paths in the script's `Args` class.
The [script reference](../docs/SCRIPT_REFERENCE.md) lists the other entry points.

## Checking Industry inputs

After preparing the full set of Industry files and generated feedback,
check the file locations, array dimensions and Python syntax.

```bash
bash scripts/run_python.sh scripts/validate_project.py
```
