# -*- coding: utf-8 -*-
"""
Custom Test Sample Comparison Script
Test and compare pre-trained and fine-tuned BERT models using custom test samples
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Model paths
PRETRAINED_MODEL = "bert-base-uncased"
TRAINED_MODEL_PATH = "./training_result/bert_spam_clsweights/checkpoint-837"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_MODEL)

# Load models
print("Loading pre-trained model...")
pretrained_model = AutoModelForSequenceClassification.from_pretrained(
    PRETRAINED_MODEL,
    num_labels=2,
    id2label={0: "ham", 1: "spam"},
    label2id={"ham": 0, "spam": 1},
).to(device)
pretrained_model.eval()

print("Loading fine-tuned model...")
trained_model = AutoModelForSequenceClassification.from_pretrained(
    TRAINED_MODEL_PATH
).to(device)
trained_model.eval()

# Custom test samples (with ground truth labels)
custom_test_samples = [
    {"text": "Get your job done", "label": "ham"},
    {"text": "Get over $1000 prize by visiting ham.prize.com", "label": "spam"},
    {"text": "Check your place at $doordash.com", "label": "spam"},
    {"text": "Free entry in 2 a wkly comp to win FA Cup final tkts", "label": "spam"},
    {"text": "Hi, how are you doing today?", "label": "ham"},
    {"text": "URGENT! You have won a 1 week FREE membership!", "label": "spam"},
    {"text": "Congratulations! You've been selected for a special offer.", "label": "spam"},
    {"text": "Meeting scheduled for tomorrow at 3pm", "label": "ham"},
    {"text": "Click here to claim your prize now!!!", "label": "spam"},
    {"text": "Thanks for your email, I'll get back to you soon.", "label": "ham"},
    {"text": "WINNER!! You have won $5000 cash prize!", "label": "spam"},
    {"text": "Can we reschedule our meeting to next week?", "label": "ham"},
    {"text": "Limited time offer! Buy now and save 50%!", "label": "spam"},
    {"text": "I'll send you the report by end of day.", "label": "ham"},
    {"text": "Act now! Limited stock available!", "label": "spam"},
]

def predict_with_model(model, text):
    """Make prediction using the model"""
    tokens = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    ).to(device)
    
    with torch.no_grad():
        outputs = model(**tokens)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)[0]
        spam_prob = probs[1].item()
        ham_prob = probs[0].item()
        prediction = "spam" if spam_prob > 0.5 else "ham"
    
    return prediction, spam_prob, ham_prob

# Make predictions for each sample
results = []
for sample in custom_test_samples:
    text = sample["text"]
    true_label = sample["label"]
    
    # Pre-trained model prediction
    pretrained_pred, pretrained_spam_prob, pretrained_ham_prob = predict_with_model(
        pretrained_model, text
    )
    
    # Fine-tuned model prediction
    trained_pred, trained_spam_prob, trained_ham_prob = predict_with_model(
        trained_model, text
    )
    
    # Check if prediction is correct
    pretrained_correct = "✓" if pretrained_pred == true_label else "✗"
    trained_correct = "✓" if trained_pred == true_label else "✗"
    
    results.append({
        "Text": text[:50] + "..." if len(text) > 50 else text,
        "True Label": true_label.upper(),
        "Pre-trained Prediction": pretrained_pred.upper(),
        "Pre-trained SPAM Prob": f"{pretrained_spam_prob:.4f}",
        "Pre-trained Correct": pretrained_correct,
        "Fine-tuned Prediction": trained_pred.upper(),
        "Fine-tuned SPAM Prob": f"{trained_spam_prob:.4f}",
        "Fine-tuned Correct": trained_correct,
    })

# Create DataFrame
df_results = pd.DataFrame(results)

# Print table
print("\n" + "="*120)
print("Custom Test Sample Comparison Results")
print("="*120)
print(df_results.to_string(index=False))
print("="*120)

# Calculate accuracy
pretrained_correct_count = sum(1 for r in results if r["Pre-trained Correct"] == "✓")
trained_correct_count = sum(1 for r in results if r["Fine-tuned Correct"] == "✓")
total_samples = len(results)

pretrained_accuracy = pretrained_correct_count / total_samples
trained_accuracy = trained_correct_count / total_samples

print(f"\nAccuracy Statistics:")
print(f"Pre-trained BERT: {pretrained_correct_count}/{total_samples} = {pretrained_accuracy:.2%}")
print(f"Fine-tuned BERT: {trained_correct_count}/{total_samples} = {trained_accuracy:.2%}")
print(f"Performance Improvement: {(trained_accuracy - pretrained_accuracy):.2%}")

# Save to CSV
df_results.to_csv("custom_test_comparison.csv", index=False, encoding='utf-8-sig')
print(f"\nResults saved to: custom_test_comparison.csv")

# Prepare data for confusion matrices
true_labels = [0 if r["True Label"] == "HAM" else 1 for r in results]
pretrained_preds = [0 if r["Pre-trained Prediction"] == "HAM" else 1 for r in results]
trained_preds = [0 if r["Fine-tuned Prediction"] == "HAM" else 1 for r in results]

# Create visualization charts
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Custom Test Sample Model Comparison Analysis', fontsize=16, fontweight='bold')

# 1. Confusion Matrix for Pre-trained BERT
ax1 = axes[0, 0]
cm_pretrained = confusion_matrix(true_labels, pretrained_preds, labels=[0, 1])
disp_pretrained = ConfusionMatrixDisplay(confusion_matrix=cm_pretrained, display_labels=["HAM", "SPAM"])
disp_pretrained.plot(ax=ax1, values_format='d', cmap='Blues')
ax1.set_title('Pre-trained BERT Confusion Matrix', fontsize=14, fontweight='bold')

# 2. Confusion Matrix for Fine-tuned BERT
ax2 = axes[0, 1]
cm_trained = confusion_matrix(true_labels, trained_preds, labels=[0, 1])
disp_trained = ConfusionMatrixDisplay(confusion_matrix=cm_trained, display_labels=["HAM", "SPAM"])
disp_trained.plot(ax=ax2, values_format='d', cmap='Greens')
ax2.set_title('Fine-tuned BERT Confusion Matrix', fontsize=14, fontweight='bold')

# 3. SPAM probability comparison for each sample
ax3 = axes[1, 0]
sample_indices = range(len(results))
pretrained_probs = [float(r["Pre-trained SPAM Prob"]) for r in results]
trained_probs = [float(r["Fine-tuned SPAM Prob"]) for r in results]
true_labels_for_plot = [1 if r["True Label"] == "SPAM" else 0 for r in results]

x = np.arange(len(sample_indices))
width = 0.35
ax3.bar(x - width/2, pretrained_probs, width, label='Pre-trained BERT', 
        color='#FF6B6B', alpha=0.7, edgecolor='black')
ax3.bar(x + width/2, trained_probs, width, label='Fine-tuned BERT', 
        color='#4ECDC4', alpha=0.7, edgecolor='black')
ax3.scatter(x, true_labels_for_plot, color='gold', s=100, zorder=5, 
           label='True Label', marker='*', edgecolors='black', linewidths=1)
ax3.set_xlabel('Test Sample Index', fontsize=12)
ax3.set_ylabel('SPAM Probability', fontsize=12)
ax3.set_title('SPAM Probability Prediction Comparison by Sample', fontsize=14, fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels([f'Sample {i+1}' for i in range(len(sample_indices))], rotation=45, ha='right')
ax3.legend(fontsize=10)
ax3.grid(axis='y', alpha=0.3, linestyle='--')
ax3.set_ylim([-0.1, 1.1])

# 4. Prediction agreement analysis
ax4 = axes[1, 1]
agree_count = sum(1 for r in results if r["Pre-trained Prediction"] == r["Fine-tuned Prediction"])
disagree_count = total_samples - agree_count
ax4.pie([agree_count, disagree_count], 
        labels=[f'Agree ({agree_count})', f'Disagree ({disagree_count})'],
        autopct='%1.1f%%',
        startangle=90,
        colors=['#95E1D3', '#F38181'],
        textprops={'fontsize': 11, 'fontweight': 'bold'})
ax4.set_title('Model Prediction Agreement', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('custom_test_comparison.png', dpi=300, bbox_inches='tight')
print(f"Visualization charts saved to: custom_test_comparison.png")
plt.show()

print("\n" + "="*120)
print("Analysis completed!")
print("="*120)

