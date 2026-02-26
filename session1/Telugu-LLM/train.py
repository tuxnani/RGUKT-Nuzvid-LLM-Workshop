import os
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling
)

# -------------------------------
# 1. Load and prepare dataset
# -------------------------------
data_file = "data/telugu_sentences.txt"   # path to your sentences

with open(data_file, "r", encoding="utf-8") as f:
    lines = [line.strip() for line in f if line.strip()]

# If you have frequencies, you can expand the list:
# freq_file = "data/frequencies.txt"  # each line corresponds to a sentence count
# with open(freq_file, "r") as f:
#     freqs = [int(line.strip()) for line in f]
# expanded_lines = []
# for line, freq in zip(lines, freqs):
#     expanded_lines.extend([line] * freq)
# lines = expanded_lines

# Create a Hugging Face Dataset
dataset = Dataset.from_dict({"text": lines})

# -------------------------------
# 2. Load tokenizer and model
# -------------------------------
model_name = "distilgpt2"          # small English model; you can also try "ai4bharat/IndicBERT" but it's not GPT-like
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Set pad token (GPT-2 doesn't have one by default)
tokenizer.pad_token = tokenizer.eos_token

# -------------------------------
# 3. Tokenize the dataset
# -------------------------------
def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=128,            # adjust based on your sentence lengths
        padding="max_length",
    )

tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])

# Data collator dynamically pads batches
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,                     # we are doing causal LM (not masked LM)
)

# -------------------------------
# 4. Set training arguments
# -------------------------------
training_args = TrainingArguments(
    output_dir="./results",          # where to save checkpoints
    overwrite_output_dir=True,
    num_train_epochs=10,             # start with 10 epochs for small data
    per_device_train_batch_size=4,   # reduce if you run out of memory
    save_steps=500,
    save_total_limit=2,
    logging_dir="./logs",
    logging_steps=100,
    learning_rate=5e-5,
    warmup_steps=100,
    prediction_loss_only=True,
    fp16=False,                      # set True if you have a GPU that supports fp16
)

# -------------------------------
# 5. Train
# -------------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=data_collator,
    train_dataset=tokenized_dataset,
)

trainer.train()

# -------------------------------
# 6. Save the final model
# -------------------------------
model.save_pretrained("./telugu_gpt2")
tokenizer.save_pretrained("./telugu_gpt2")
print("✅ Training completed. Model saved in ./telugu_gpt2")