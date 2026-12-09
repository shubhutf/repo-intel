"""Fine-tune bge-small on issue -> changed-function pairs. Runs on a free Kaggle or Colab GPU (T4), ~20-40 min.

How to run on Kaggle (free account, phone-verified for GPU):
  1. Datasets -> New Dataset -> upload data/swebench/train/pairs.jsonl (name it "repo-intel-pairs").
  2. Code -> New Notebook -> Settings: Accelerator "GPU T4 x2", Internet "On".
     Add Input -> your dataset "repo-intel-pairs".
  3. Paste this whole file into one cell and run it.
  4. Download /kaggle/working/bge-small-repo-intel.zip (Output tab) and unzip it into
     data/models/bge-small-repo-intel/ in the repo-intel folder.
  Or on Google Colab (Runtime -> Change runtime type -> T4 GPU; often faster to get than Kaggle's
  GPU queue): upload pairs.jsonl (or gzip parts of it, joined with `zcat part*.gz > pairs.jsonl`)
  and this file with the Files panel, run `!python finetune_retriever.py` in a cell (~5 min on a T4),
  then download /content/bge-small-repo-intel.zip from the Files panel.
  Then measure it on the dev split (never tune on test):
     uv run python eval/run_eval.py data/swebench/swe_lite_test.parquet dev --method dense \
         --keep-examples --model data/models/bge-small-repo-intel

What it learns: for each issue, the function its fix changed should be closer to the issue than
(a) the other functions of the same file (hard negatives) and (b) every other example's functions
in the same batch (in-batch negatives). Loss: MultipleNegativesRankingLoss (contrastive).
The text format is exactly what repo-intel embeds: query = the issue text as is (no prefix),
document = path + name + code, 512 tokens, normalized vectors.
"""

import glob
import json
import os
import random
import shutil
import subprocess
import sys

ON_KAGGLE = os.path.isdir("/kaggle/input")  # Colab also has a /kaggle folder, but no input datasets
ON_COLAB = not ON_KAGGLE and os.path.isdir("/content")
WORK = "/kaggle/working" if ON_KAGGLE else "/content"
if ON_KAGGLE or ON_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers>=3.0", "datasets"], check=True)

from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
    losses,
)
from sentence_transformers.training_args import BatchSamplers
from torch.cuda import is_available as has_gpu

BASE_MODEL = "BAAI/bge-small-en-v1.5"  # the model repo-intel uses today
# Defaults are Kaggle's / Colab's folders; PAIRS / OUTPUT / MAX_ISSUES let it run locally as a quick smoke test.
OUTPUT = os.environ.get("OUTPUT", WORK + "/bge-small-repo-intel")
MAX_ISSUES = int(os.environ.get("MAX_ISSUES", "0"))  # 0 = all
BATCH = int(os.environ.get("BATCH", "32"))  # more in-batch negatives is better; 32 x 512 tokens fits a T4 in fp16
SEED = 0
# A few refactors change hundreds of functions (one: 912) and would be most of the data otherwise
# (77% of all positives come from issues with more than 5); typical bug fixes change 1-2.
MAX_POSITIVES = 3

# ---- data: one (issue, positive, hard negative) row per gold function ----
if os.environ.get("PAIRS"):
    path = os.environ["PAIRS"]
elif ON_KAGGLE:
    path = glob.glob("/kaggle/input/**/pairs.jsonl", recursive=True)[0]
else:
    path = "/content/pairs.jsonl"
with open(path, encoding="utf-8") as file:
    examples = [json.loads(line) for line in file]
rng = random.Random(SEED)
rng.shuffle(examples)
examples = examples[:MAX_ISSUES] if MAX_ISSUES else examples

# Hold out 5% of the *issues* to watch for overfitting (the real test is our dev split, later).
cut = int(len(examples) * 0.95)
rows = {"train": [], "valid": []}
for i, example in enumerate(examples):
    split = "train" if i < cut else "valid"
    for j, positive in enumerate(example["positives"][:MAX_POSITIVES]):
        negatives = example["negatives"] or [rng.choice(examples)["positives"][0]]  # a file with one function
        rows[split].append({"anchor": example["query"], "positive": positive,
                            "negative": negatives[j % len(negatives)]})
train = Dataset.from_list(rows["train"])
valid = Dataset.from_list(rows["valid"])
print(f"{len(examples)} issues -> {len(train)} train rows, {len(valid)} validation rows")

# ---- model and training ----
model = SentenceTransformer(BASE_MODEL)
model.max_seq_length = 512
loss = losses.MultipleNegativesRankingLoss(model)  # cosine similarity * 20, cross-entropy over the batch

args = SentenceTransformerTrainingArguments(
    output_dir=OUTPUT + "-checkpoints",
    num_train_epochs=1,  # one pass: small data, and we want to adapt the model, not overwrite it
    per_device_train_batch_size=BATCH,
    per_device_eval_batch_size=BATCH,
    learning_rate=2e-5,
    warmup_ratio=0.1,
    fp16=has_gpu(),  # half precision on the GPU: ~2x faster, half the memory
    batch_sampler=BatchSamplers.NO_DUPLICATES,  # the same issue twice in a batch would be a false negative
    eval_strategy="steps",
    eval_steps=100,
    logging_steps=50,
    save_strategy="no",
    seed=SEED,
    report_to="none",
)
trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=train, eval_dataset=valid, loss=loss)
print("validation loss before:", trainer.evaluate()["eval_loss"])
trainer.train()
print("validation loss after:", trainer.evaluate()["eval_loss"])

model.save(OUTPUT)
shutil.make_archive(OUTPUT, "zip", OUTPUT)
print("saved", OUTPUT + ".zip")
