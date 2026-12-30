# LEA

[Reinforcement Learning-based Recommender Systems with Large Language Models for State Reward and Action Modeling](https://doi.org/10.1145/3626772.3657767) · SIGIR 2024 · [PDF](paper/SIGIR24.pdf)

LEASR uses a language model to prepare three kinds of feedback for sequential recommendation. **State** represents the interaction history, **reward** scores candidate items, and **action** supplies an additional positive item for training. At ranking time, the sequence encoder scores items without calling the language model.

## Setup

Use Python 3.10 and install PyTorch for your hardware. Preparing LE from scratch requires access to Mistral-7B-v0.1 and the item metadata. The [LE workflow](docs/WORKFLOW.md) trains one shared adapter for State and Reward and uses it to choose an augmented action from five candidates.

```bash
git clone https://github.com/jieWANGforwork/LEA.git
cd LEA
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

## Select a dataset

Pass a dataset name with `--dataset`. The name selects both `data/external/<dataset>/` and `artifacts/<dataset>/`. You can change the parent directories with `--data-root` and `--artifact-root`. Data and model weights are supplied separately.

`Books` is an example directory name. Preview the resolved files and dimensions before preparing any data.

```bash
dataset=Books
python3 scripts/validate_project.py --dataset "$dataset" --layout-only
```

1. Arrange the [item tables and interaction sequences](data/README.md).
2. Prepare the [offline LE inputs](docs/WORKFLOW.md) with an existing top-five list or ranker, or supply the [aligned artifacts](artifacts/README.md) directly.
3. Check the inputs for the selected dataset and start training.

```bash
python3 scripts/validate_project.py --dataset "$dataset" --eval-split val
./scripts/run_python.sh code/formal_training/sasrec/sa2c/leasr.py \
  --dataset "$dataset"
```

## Model dimensions

| Option | Default | Controls |
| --- | ---: | --- |
| `--sequence-dim` | 64 | Item embeddings, sequence encoder and ranking head input |
| `--state-dim` | 4096 | Width of each stored LM state |
| `--projection-dim` | Same as `--state-dim` | Output of `score_head1` |

The Q head receives the sequence state concatenated with the projected LM state. Its default input width is **64 + 4096 = 4160**. With `--projection-dim 64` the input width is 128 and the stored states stay 4096-dimensional.

## Training

The following defaults describe the LEASR implementation in this repository. The offline LE settings are listed in the [preparation guide](docs/WORKFLOW.md).

For each batch, the [training entry point](code/formal_training/sasrec/sa2c/leasr.py) randomly picks one network as Main and uses the other as Target. Each network has its own Adam optimizer with separate learning rates for the sequence encoder and Q head. Both networks share one `score_head1` projection with its own Adam optimizer. Each batch updates the current Main network and the shared projection once.

| Parameter | Default |
| --- | ---: |
| Sequence and ranking learning rate | 0.001 |
| Q head learning rate | 0.00085 |
| Shared projection learning rate | 0.000025 |
| Batch size | 200 |
| Dropout | 0.4 |
| Discount | 0.85 |
| Advantage clipping | [0, 10] |
| Augmented action loss coefficient | 0.075 |
| Negative Q loss coefficient | 0.1 |
| Random seed | 777 |

Training follows input order and resamples the paired negative action and reward every 50 epochs. The observed and augmented supervised losses each use batch-level advantage weighting.

## Validation and checkpoints

Every 500 updates, both networks are evaluated on validation data. The selection score is the sum of HR and NDCG at 1, 5, 10 and 20. A tie favors the earlier step, then Main at the same step. Training stops after 12 consecutive checks without improvement.

Each run creates a new directory under `artifacts/<dataset>/leasr/`. Use `--run-dir` to name a new directory explicitly.

- `checkpoints/step_<n>/` contains both networks, the shared projection and a `record.json` with the network roles, scores and update counts. The best and latest steps also retain `training_state.pt` with all three Adam states and the random number generator states.
- `selection.json` records the best validation checkpoint before the test split is opened. The selected network and its projection are restored from the same step. Only this network is scored on the test split. The result goes to `test.json`.

To continue an interrupted run, set `RUN_DIR` to the run directory printed at startup. The resume check verifies the training and validation inputs, model dimensions, device type and training settings.

```bash
./scripts/run_python.sh code/formal_training/sasrec/sa2c/leasr.py \
  --dataset "$dataset" --resume "$RUN_DIR"
```

## Citation

```bibtex
@inproceedings{wang2024reinforcement,
  author    = {Jie Wang and Alexandros Karatzoglou and Ioannis Arapakis and Joemon M. Jose},
  title     = {Reinforcement Learning-based Recommender Systems with Large Language Models for State Reward and Action Modeling},
  booktitle = {Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval},
  pages     = {375--385},
  year      = {2024},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3626772.3657767}
}
```
