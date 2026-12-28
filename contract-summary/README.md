# Contract summary LLM

Compare direct prompting, retrieval-augmented prompting and a LoRA-adapted causal language model on the same contracts. The demo reports per-contract summaries, latency, token counts, estimated token cost and error indicators.

## Quick start

From this directory, the offline demonstration needs only Python 3.11 or newer.

```bash
python3 -m contract_summary.cli demo
```

This uses two fictional contracts and deterministic extractive baselines. It does not run an LLM or simulate fine-tuning.

## Model comparison

Use a Python 3.11 environment with sufficient RAM and disk for model downloads. GPU acceleration is optional; CPU training can be slow. Network access is required for the first run.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m contract_summary.cli train --limit 50 --epochs 1
python -m contract_summary.cli compare --adapter artifacts/lora --limit 5 > results.json
python -m pytest -q
```

The default model is Qwen/Qwen2.5-0.5B-Instruct. Pass the same `--base` to training and comparison to change it. Training saves a PEFT adapter locally. The comparison loads the base and adapter, and uses a ChromaDB in-memory collection with MiniLM embeddings for retrieval. It retrieves up to four overlapping chunks per contract. Model loading and embedding initialization are excluded from timings; retrieval and generation are included. Each method runs sequentially, so timings are indicative and can include warm-up effects.

Optional `--input-cost` and `--output-cost` specify hypothetical USD per million model tokens. Defaults are zero for local inference. Training, embedding, hardware and storage costs are excluded.

## Evaluation

The [CUAD QA dataset](https://huggingface.co/datasets/theatticusproject/cuad-qa) supplies contract text and expert-marked spans. Training uses its train split and comparison uses its test split. The first six distinct annotated spans per contract form an extractive reference. These are proxy targets, not expert-written summaries. Samples are sorted by title for reproducibility; small limits are not representative.

Reference token F1 measures word overlap. Missing reference words and unsupported numeric strings are simple error indicators. Novel-word fraction measures vocabulary absent from the source and is not a hallucination score. Paraphrases can trigger these indicators, and factual errors can pass them. Review summaries against the contract manually before drawing conclusions. Long inputs are truncated to the model input budget, which can omit relevant clauses. Retrieval can also miss clauses. Results are research aids and require legal review.

## Attribution

CUAD is maintained by The Atticus Project and distributed under CC BY 4.0. See the [dataset card](https://huggingface.co/datasets/theatticusproject/cuad-qa) and [Hendrycks et al.](https://arxiv.org/abs/2103.06268). The underlying contracts may have separate rights considerations.

## Recorded LoRA experiment

We fine-tuned Qwen2.5-0.5B-Instruct using PEFT and LoRA on Apple Silicon.

### Training

- 5 CUAD training contracts
- 10 grounded training examples
- 4,399,104 trainable parameters (0.88% of the model)
- Adapter saved in artifacts/lora-grounded

### Comparison results

One held-out CUAD contract was evaluated on expiration information.

| Method | Reference F1 | Time |
|---|---:|---:|
| Prompting | 0.235 | 1.56s |
| RAG | 0.195 | 1.48s |
| LoRA | 0.963 | 2.00s |

LoRA reproduced the annotated clause, including its redacted details.

### Limitations

The experiment covers one held-out contract and one extraction task.
F1 measures word overlap and can miss factual errors.
Inference ran locally without paid API calls.
Hardware and electricity costs were not measured.

### Reproduce training

Run python -m contract_summary.train_grounded from the project directory.

The dataset loader uses a deterministic contract-level split.
Evaluation scores are recorded in reports/comparison.json.
