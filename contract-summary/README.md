# Contract Summary LLM

A small experiment comparing direct prompting, ChromaDB retrieval and LoRA adaptation for extracting contract information with Qwen2.5-0.5B-Instruct.

## Recorded experiment

Five CUAD training contracts produced 10 usable training examples. LoRA updated 4,399,104 parameters, about 0.88% of the model. Training ran on Apple Silicon.

One held-out contract was evaluated on expiration information.

| Method | Reference F1 | Time |
|---|---:|---:|
| Prompting | 0.235 | 1.56 s |
| RAG | 0.195 | 1.48 s |
| LoRA | 0.963 | 2.00 s |

LoRA preserved the annotated clause and its redactions in this example. These numbers cover one contract and one task. They do not establish overall model quality. F1 measures word overlap and can miss factual errors. Timings include retrieval when used and come from one run. Inference used no paid API; hardware and electricity costs were not measured.

The original results are in [reports/comparison.json](reports/comparison.json).

## Setup

Run these commands from the `contract-summary` directory. Python 3.12 was used for the recorded experiment. Model and dataset downloads require network access and disk space. Training can take a long time.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Offline demo

```bash
python -m contract_summary.cli demo
```

This runs deterministic extractive baselines on fictional contracts. It does not load an LLM.

## Train and evaluate

Train the adapter using the grounded examples:

```bash
python -m contract_summary.train_grounded
```

The script saves the adapter to `artifacts/lora-grounded`. Running it again writes to the same location. The script uses five training contracts by default.

After training, run the comparison:

```bash
python -m contract_summary.evaluate_grounded
```

This writes `reports/comparison-rerun.json`. Timing can vary between runs. The evaluation uses one contract selected from the held-out split and asks for expiration information. The comparison uses the base model for prompting and retrieval and enables the adapter for LoRA.

## How the data is prepared

The loader reads the official CUAD JSON file and assigns contracts to a deterministic split using a hash of each title. This is a custom approximate 80/20 split. It differs from the official benchmark split.

The training script selects annotated clauses that can be found in the contract text, builds short surrounding contexts and masks prompt tokens in the training loss. Some annotations are skipped when they cannot be matched or exceed the token budget. Evaluation uses a fixed context budget, so relevant clauses can be missed.

## Project files

- [Data loading](contract_summary/data.py)
- [Target preparation](contract_summary/targets.py)
- [LoRA training](contract_summary/train_grounded.py)
- [Evaluation](contract_summary/evaluate_grounded.py)
- [Model and retrieval helpers](contract_summary/models.py)
- [Unit tests](tests/test_core.py)

The unit tests cover chunking and basic metrics:

```bash
python -m pytest -q
```

## Attribution

CUAD is maintained by The Atticus Project and distributed under CC BY 4.0. See the [CUAD dataset](https://huggingface.co/datasets/theatticusproject/cuad) and [CUAD paper](https://arxiv.org/abs/2103.06268). The underlying contracts may have separate rights considerations.
