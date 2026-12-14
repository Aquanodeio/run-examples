"""A short LoRA fine-tune with Unsloth. Saves the adapter to the outputs directory."""
import os

from unsloth import FastLanguageModel  # import first: Unsloth patches trl and transformers

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

out_dir = os.environ.get("AQ_OUTPUTS_DIR", "/workspace/outputs")
os.makedirs(out_dir, exist_ok=True)

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-0.5B-Instruct",
    max_seq_length=1024,
    load_in_4bit=False,
)
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

dataset = load_dataset("yahma/alpaca-cleaned", split="train[:200]")


def to_text(row):
    prompt = row["instruction"] + ("\n\n" + row["input"] if row["input"] else "")
    return {"text": f"### Instruction:\n{prompt}\n\n### Response:\n{row['output']}{tokenizer.eos_token}"}


dataset = dataset.map(to_text)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    processing_class=tokenizer,
    args=SFTConfig(
        dataset_text_field="text",
        max_seq_length=1024,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        max_steps=30,
        learning_rate=2e-4,
        logging_steps=5,
        output_dir=os.path.join(out_dir, "trainer"),
        report_to="none",
    ),
)
trainer.train()
model.save_pretrained(os.path.join(out_dir, "lora-adapter"))
tokenizer.save_pretrained(os.path.join(out_dir, "lora-adapter"))
print("RUN OK adapter saved to", os.path.join(out_dir, "lora-adapter"))
