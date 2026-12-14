# Aquanode Run examples

Small, public starting points for `aq run --git` and the Run page on
https://console.aquanode.io/run. Each folder is self-contained: a
`requirements.txt` and one script that writes its results to
`/workspace/outputs` (or `$AQ_OUTPUTS_DIR` when set).

| Folder | Command | What it does |
| --- | --- | --- |
| `vllm` | `python generate.py` | Offline batch generation with vLLM on a small model |
| `unsloth` | `python finetune.py` | A 30-step LoRA fine-tune with Unsloth, adapter saved to outputs |
| `grpo` | `python train.py` | A 20-step GRPO run with TRL and a toy reward, checkpoint saved to outputs |

Run one with the CLI:

    aq run --git https://github.com/Aquanodeio/run-examples -- python vllm/generate.py

These are starting points, not benchmarks: model, steps and batch sizes are small on purpose.
