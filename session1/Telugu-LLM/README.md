\## 📦 Prerequisites

\- \*\*Python 3.8+\*\* installed (\[python.org](https://www.python.org/downloads/))

\- \*\*pip\*\* (included with Python)

\- \*\*Git\*\* (optional, for cloning repos)

\- At least \*\*4 GB RAM\*\* (8 GB recommended)

\- (Optional) NVIDIA GPU with CUDA for faster training



---



\## 🧱 Step‑by‑Step Procedure



\### 1. Set up a virtual environment (recommended)

Open \*\*Command Prompt\*\* (or PowerShell) and run:

```cmd

python -m venv telugu\_llm\_env

telugu\_llm\_env\\Scripts\\activate

```

Your prompt should now show `(telugu\_llm\_env)`.



\### 2. Install required packages

```cmd

pip install transformers datasets torch accelerate

```

\- `transformers`: Hugging Face models and tokenizers  

\- `datasets`: easy data handling  

\- `torch`: PyTorch backend  

\- `accelerate`: optimises training on your hardware



\### 3. Prepare your data

Assume you have a file `telugu\_sentences.txt` with one sentence per line:

```

నేను తెలుగులో మాట్లాడతాను.

మీరు ఎలా ఉన్నారు?

ఈ రోజు వాతావరణం చాలా బాగుంది.

...

```

If you have \*\*frequencies\*\*, you can simply repeat each sentence according to its count, or use a weighted sampler later (we’ll show a simple repetition approach).



Place this file in a folder, e.g. `C:\\telugu\_llm\\data\\`.



\### 4. Create the training script

Create a new file named `train.py` in your project folder (e.g. `C:\\telugu\_llm\\train.py`). Copy the code below.



```python

import os

from datasets import Dataset

from transformers import (

&nbsp;   AutoTokenizer,

&nbsp;   AutoModelForCausalLM,

&nbsp;   Trainer,

&nbsp;   TrainingArguments,

&nbsp;   DataCollatorForLanguageModeling

)



\# -------------------------------

\# 1. Load and prepare dataset

\# -------------------------------

data\_file = "data/telugu\_sentences.txt"   # path to your sentences



with open(data\_file, "r", encoding="utf-8") as f:

&nbsp;   lines = \[line.strip() for line in f if line.strip()]



\# If you have frequencies, you can expand the list:

\# freq\_file = "data/frequencies.txt"  # each line corresponds to a sentence count

\# with open(freq\_file, "r") as f:

\#     freqs = \[int(line.strip()) for line in f]

\# expanded\_lines = \[]

\# for line, freq in zip(lines, freqs):

\#     expanded\_lines.extend(\[line] \* freq)

\# lines = expanded\_lines



\# Create a Hugging Face Dataset

dataset = Dataset.from\_dict({"text": lines})



\# -------------------------------

\# 2. Load tokenizer and model

\# -------------------------------

model\_name = "distilgpt2"          # small English model; you can also try "ai4bharat/IndicBERT" but it's not GPT-like

tokenizer = AutoTokenizer.from\_pretrained(model\_name)

model = AutoModelForCausalLM.from\_pretrained(model\_name)



\# Set pad token (GPT-2 doesn't have one by default)

tokenizer.pad\_token = tokenizer.eos\_token



\# -------------------------------

\# 3. Tokenize the dataset

\# -------------------------------

def tokenize\_function(examples):

&nbsp;   return tokenizer(

&nbsp;       examples\["text"],

&nbsp;       truncation=True,

&nbsp;       max\_length=128,            # adjust based on your sentence lengths

&nbsp;       padding="max\_length",

&nbsp;   )



tokenized\_dataset = dataset.map(tokenize\_function, batched=True, remove\_columns=\["text"])



\# Data collator dynamically pads batches

data\_collator = DataCollatorForLanguageModeling(

&nbsp;   tokenizer=tokenizer,

&nbsp;   mlm=False,                     # we are doing causal LM (not masked LM)

)



\# -------------------------------

\# 4. Set training arguments

\# -------------------------------

training\_args = TrainingArguments(

&nbsp;   output\_dir="./results",          # where to save checkpoints

&nbsp;   overwrite\_output\_dir=True,

&nbsp;   num\_train\_epochs=10,             # start with 10 epochs for small data

&nbsp;   per\_device\_train\_batch\_size=4,   # reduce if you run out of memory

&nbsp;   save\_steps=500,

&nbsp;   save\_total\_limit=2,

&nbsp;   logging\_dir="./logs",

&nbsp;   logging\_steps=100,

&nbsp;   learning\_rate=5e-5,

&nbsp;   warmup\_steps=100,

&nbsp;   prediction\_loss\_only=True,

&nbsp;   fp16=False,                      # set True if you have a GPU that supports fp16

)



\# -------------------------------

\# 5. Train

\# -------------------------------

trainer = Trainer(

&nbsp;   model=model,

&nbsp;   args=training\_args,

&nbsp;   data\_collator=data\_collator,

&nbsp;   train\_dataset=tokenized\_dataset,

)



trainer.train()



\# -------------------------------

\# 6. Save the final model

\# -------------------------------

model.save\_pretrained("./telugu\_gpt2")

tokenizer.save\_pretrained("./telugu\_gpt2")

print("✅ Training completed. Model saved in ./telugu\_gpt2")

```



\### 5. Run the training

In your activated virtual environment, navigate to the folder containing `train.py` and run:

```cmd

python train.py

```

Training will start. On a CPU it may take a few minutes per epoch; on a GPU it will be much faster.



\### 6. Test your model

Create another script `test.py` to generate text:

```python

from transformers import AutoTokenizer, AutoModelForCausalLM



model\_path = "./telugu\_gpt2"

tokenizer = AutoTokenizer.from\_pretrained(model\_path)

model = AutoModelForCausalLM.from\_pretrained(model\_path)



input\_text = "నేను తెలుగులో"

inputs = tokenizer(input\_text, return\_tensors="pt")



\# Generate

outputs = model.generate(

&nbsp;   inputs.input\_ids,

&nbsp;   max\_length=50,

&nbsp;   temperature=0.7,

&nbsp;   do\_sample=True,

&nbsp;   pad\_token\_id=tokenizer.eos\_token\_id

)



generated = tokenizer.decode(outputs\[0], skip\_special\_tokens=True)

print(generated)

```

Run it:

```cmd

python test.py

```



---



\## 🔍 Important Notes for Small Data



\- \*\*Overfitting\*\*: With very few sentences, the model may memorise them. Use a small number of epochs (5‑10) and monitor loss. If loss goes to near zero, you are overfitting – stop earlier.

\- \*\*Data repetition\*\*: If you have frequencies, expanding the list as shown in the commented code works, but you can also use a `WeightedRandomSampler` for more control (ask if you need this).

\- \*\*Tokenization\*\*: GPT‑2’s tokenizer is trained mostly on English. It can handle Telugu script because Unicode characters are broken into bytes, but it may not be optimal. For better Telugu handling, consider using a multilingual tokenizer like `xlm-roberta-base` (though that model is not autoregressive). Stick with GPT‑2 for simplicity.

\- \*\*Hardware\*\*: If you have limited RAM, reduce `max\_length` and `per\_device\_train\_batch\_size`.



---



\## 📁 Expected Folder Structure

```

C:\\telugu\_llm\\

│

├── data\\

│   └── telugu\_sentences.txt

├── telugu\_llm\_env\\          (virtual environment)

├── train.py

├── test.py

├── results\\                 (checkpoints during training)

└── telugu\_gpt2\\             (final model)

```



---



\## 🚀 Next Steps

\- Try a slightly larger model like `gpt2` (instead of `distilgpt2`) if you have more data and compute.

\- For Telugu‑specific generation, you could fine‑tune an Indic model like `ai4bharat/IndicGPT` (if available) – check Hugging Face.

\- Use the fine‑tuned model in a simple web app or chatbot.



If you run into any issues (e.g., out‑of‑memory, tokenizer errors), feel free to ask for help!

