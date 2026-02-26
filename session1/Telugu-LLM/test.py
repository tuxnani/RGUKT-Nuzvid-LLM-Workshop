from transformers import AutoTokenizer, AutoModelForCausalLM

model_path = "./telugu_gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)

input_text = "నేను తెలుగులో"
inputs = tokenizer(input_text, return_tensors="pt")

# Generate
outputs = model.generate(
    inputs.input_ids,
    max_length=50,
    temperature=0.7,
    do_sample=True,
    pad_token_id=tokenizer.eos_token_id
)

generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(generated)