# LEA

[Reinforcement Learning-based Recommender Systems with Large Language Models for State Reward and Action Modeling](https://doi.org/10.1145/3626772.3657767) · SIGIR 2024 · [PDF](paper/SIGIR24.pdf)

LEASR uses a language model to prepare three kinds of feedback for sequential recommendation. **State** represents the interaction history, **reward** scores candidate items, and **action** supplies an additional positive item for training. At ranking time, the sequence encoder scores items without calling the language model.

## Setup

Use Python 3.10 and install PyTorch for your hardware. The offline language model stages also require access to the corresponding base models and adapters.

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
python3 scripts/validate_project.py --dataset "$dataset" --eval-split val --layout-only
```

1. Arrange the [item tables and interaction sequences](data/README.md).
2. Prepare the [offline LE inputs](docs/WORKFLOW.md) or supply the [aligned artifacts](artifacts/README.md) directly.
3. Check the inputs for the selected dataset and start training.

```bash
python3 scripts/validate_project.py --dataset "$dataset" --eval-split val
./scripts/run_python.sh code/formal_training/sasrec/sa2c/leasr.py \
  --dataset "$dataset" --eval-split val
```

## Model dimensions

| Option | Default | Controls |
| --- | ---: | --- |
| `--sequence-dim` | 64 | Item embeddings, sequence encoder and ranking head input |
| `--state-dim` | 4096 | Width of each stored LM state |
| `--projection-dim` | Same as `--state-dim` | Output of `score_head1` |

The Q head receives the sequence state concatenated with the projected LM state. Its default input width is **64 + 4096 = 4160**. With `--projection-dim 64` the input width is 128 and the stored states stay 4096-dimensional.

The training loop optimizes the two recommendation networks. Its shared projection participates in the forward pass and stays outside their optimizers.

## Evaluation

The [training entry point](code/formal_training/sasrec/sa2c/leasr.py) reports HR and NDCG at 1, 5, 10 and 20 for both networks every 500 updates. The log identifies the split, step, role and network. Use `--eval-split val` for development. Omitting this option selects `test`. The entry point reports metrics without automatically selecting or saving a checkpoint.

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
