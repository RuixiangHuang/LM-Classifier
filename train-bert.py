import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import re
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    DataCollatorWithPadding, TrainingArguments, Trainer
)

from datasets import Dataset
import evaluate

import transformers
import datasets
print("transformers:", transformers.__version__)
print("datasets:", datasets.__version__)
print("evaluate:", evaluate.__version__)
print("torch:", torch.__version__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

print("\n" + "="*60)
print("Loading Dataset")
print("="*60)

file_path = './spam.csv'
try:
    df = pd.read_csv(file_path, encoding='latin-1')
    print("File read successfully. First 5 rows:")
    print(df.head())
except FileNotFoundError:
    print(f"Error: path '{file_path}' not found, please check the path")
    exit(1)
except Exception as e:
    print(f"Error in reading file: {e}")
    exit(1)

df = pd.read_csv(file_path, encoding='latin-1')[['v1', 'v2']]
df.columns = ["label", "text"]
print(f"\nDataset shape: {df.shape}")
print(df.head())
df.info()

print("\n" + "="*60)
print("Preprocessing Data")
print("="*60)

def clean_text(text):
    """Clean text by removing extra whitespace"""
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)
    return text

df["cleaned_text"] = df["text"].apply(clean_text)
df = df[df["cleaned_text"].str.strip() != ""]
print(f"After cleaning: {df.shape}")
print(df.head())

print("\n" + "="*60)
print("Label Encoding")
print("="*60)
df['label'] = df['label'].map({'ham': 0, 'spam': 1})
print("Label distribution:")
print(df['label'].value_counts())

print("\n" + "="*60)
print("Splitting Dataset")
print("="*60)
train_texts, test_texts, train_labels, test_labels = train_test_split(
    df['cleaned_text'].tolist(),
    df['label'].tolist(),
    test_size=0.2,
    random_state=42,
    stratify=df['label']
)
print(f"Training samples: {len(train_texts)}")
print(f"Test samples: {len(test_texts)}")

print("\n" + "="*60)
print("Computing Class Weights")
print("="*60)

classes = np.array([0, 1])
class_weights_np = compute_class_weight(
    class_weight='balanced',
    classes=classes,
    y=np.array(train_labels)
)

class_weights = torch.tensor(class_weights_np, dtype=torch.float).to(device)
print("Class Weights:", class_weights_np)

print("\n" + "="*60)
print("Preparing HuggingFace Dataset")
print("="*60)

checkpoint = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)

def tokenize_fn(batch):
    """Tokenize text batch"""
    return tokenizer(batch["text"], truncation=True, padding=False, max_length=128)

train_ds = Dataset.from_dict({"text": train_texts, "labels": train_labels})
test_ds = Dataset.from_dict({"text": test_texts, "labels": test_labels})

train_ds = train_ds.map(tokenize_fn, batched=True, remove_columns=["text"])
test_ds = test_ds.map(tokenize_fn, batched=True, remove_columns=["text"])

train_ds.set_format(type="torch")
test_ds.set_format(type="torch")

print("Dataset prepared successfully")

print("\n" + "="*60)
print("Loading Model")
print("="*60)

model = AutoModelForSequenceClassification.from_pretrained(
    checkpoint,
    num_labels=2,
    id2label={0: "ham", 1: "spam"},
    label2id={"ham": 0, "spam": 1},
)
print(f"Model loaded: {checkpoint}")

class WeightedTrainer(Trainer):
    """Custom trainer with weighted loss for class imbalance"""
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss = F.cross_entropy(logits, labels, weight=class_weights)
        return (loss, outputs) if return_outputs else loss

print("\n" + "="*60)
print("Setting Up Training Configuration")
print("="*60)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

training_args = TrainingArguments(
    output_dir="./training_result/bert_spam_clsweights",
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    learning_rate=2e-5,
    num_train_epochs=3,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    logging_steps=50,
    report_to="none",
    seed=42,
)

accuracy = evaluate.load("accuracy")
precision = evaluate.load("precision")
recall = evaluate.load("recall")
f1 = evaluate.load("f1")

def compute_metrics(eval_pred):
    """Compute evaluation metrics"""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy.compute(predictions=preds, references=labels)["accuracy"],
        "precision": precision.compute(predictions=preds, references=labels, average="binary")["precision"],
        "recall": recall.compute(predictions=preds, references=labels, average="binary")["recall"],
        "f1": f1.compute(predictions=preds, references=labels, average="binary")["f1"],
    }

print("\n" + "="*60)
print("Starting Training")
print("="*60)

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()

print("\n" + "="*60)
print("Final Evaluation")
print("="*60)

metrics = trainer.evaluate()
print("\nFinal Evaluation Metrics:")
for key, value in metrics.items():
    if isinstance(value, float):
        print(f"  {key}: {value:.4f}")

print("\n" + "="*60)
print("Generating Confusion Matrix")
print("="*60)

pred_output = trainer.predict(test_ds)
y_pred = np.argmax(pred_output.predictions, axis=1)
y_true = np.array(test_labels)

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["ham", "spam"])
fig, ax = plt.subplots(figsize=(8, 6))
disp.plot(ax=ax, values_format='d', cmap='Blues')
ax.set_title("Confusion Matrix (BERT + class weights)", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('training_confusion_matrix.png', dpi=300, bbox_inches='tight')
print("Confusion matrix saved to: training_confusion_matrix.png")
plt.close()

# Classification Report
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=["ham", "spam"]))