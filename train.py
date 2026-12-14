"""A short GRPO run with TRL and a toy reward. Saves the model to the outputs directory."""
import os

from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer

out_dir = os.environ.get("AQ_OUTPUTS_DIR", "/workspace/outputs")
os.makedirs(out_dir, exist_ok=True)

dataset = load_dataset("trl-lib/tldr", split="train[:256]")


def reward_len(completions, **kwargs):
    """Toy reward: completions closest to 20 characters score highest."""
    return [-abs(20 - len(c)) for c in completions]


trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    reward_funcs=reward_len,
    train_dataset=dataset,
    args=GRPOConfig(
        output_dir=os.path.join(out_dir, "grpo-model"),
        per_device_train_batch_size=8,
        num_generations=4,
        max_completion_length=64,
        max_steps=20,
        logging_steps=2,
        report_to="none",
    ),
)
trainer.train()
trainer.save_model(os.path.join(out_dir, "grpo-model"))
print("RUN OK model saved to", os.path.join(out_dir, "grpo-model"))
