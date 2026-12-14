"""Offline batch generation with vLLM. Writes result.json to the outputs directory."""
import json
import os
import time

from vllm import LLM, SamplingParams

out_dir = os.environ.get("AQ_OUTPUTS_DIR", "/workspace/outputs")
os.makedirs(out_dir, exist_ok=True)

prompts = [
    "Explain what a KV cache is in two sentences.",
    "Write a haiku about GPUs.",
    "List three uses of batch inference.",
    "What does tensor parallelism mean?",
]

llm = LLM(model="Qwen/Qwen2.5-0.5B-Instruct", max_model_len=2048, gpu_memory_utilization=0.8)
params = SamplingParams(temperature=0.7, max_tokens=128)

start = time.time()
outputs = llm.generate(prompts, params)
elapsed = time.time() - start

results = [{"prompt": o.prompt, "completion": o.outputs[0].text} for o in outputs]
tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
summary = {"seconds": round(elapsed, 2), "generated_tokens": tokens, "results": results}

with open(os.path.join(out_dir, "result.json"), "w") as f:
    json.dump(summary, f, indent=2)
print("RUN OK", json.dumps({"seconds": summary["seconds"], "generated_tokens": tokens}))
