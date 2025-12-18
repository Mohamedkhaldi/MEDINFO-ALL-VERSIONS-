#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
This script fine-tunes and compares three language models (T5, GPT-2 with LoRA, and FLAN-T5)
for a drug-related Question Answering task.
It is optimized to run on a local machine with a low-VRAM GPU (e.g., 4GB).
"""

# --- Section 1: Imports and Setup ---
print("--- Section 1: Loading libraries and setting up environment ---")

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    T5ForConditionalGeneration, T5Tokenizer,
    GPT2LMHeadModel, GPT2Tokenizer,
    AutoModelForSeq2SeqLM, AutoTokenizer,
)
from peft import get_peft_model, LoraConfig, TaskType
from sklearn.model_selection import train_test_split
import json
import re
from tqdm.auto import tqdm
import time
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")

# --- Section 2: Data Loading and Preprocessing ---
print("\n--- Section 2: Loading and preprocessing data ---")

try:
    df = pd.read_csv('drugs_data (1).csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'drugs_data (1).csv' not found.")
    print("Please make sure the dataset file is in the same directory as this script.")
    exit()


print("Dataset shape:", df.shape)

def preprocess_text(text):
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s.,!?;:()\-\']', '', text)
    return text.strip()

text_columns = ['dosage', 'active_ingredients', 'drug_interactions', 'side_effects',
                'indications', 'contraindications', 'warnings', 'precautions']
for col in text_columns:
    df[col] = df[col].apply(preprocess_text)

def create_drug_context(row):
    context_parts = [f"Drug Name: {row['drug_name']}"]
    for col in text_columns:
        if row[col] and row[col] != 'Not specified':
            context_parts.append(f"{col.replace('_', ' ').title()}: {row[col]}")
    return " | ".join(context_parts)

df['context'] = df.apply(create_drug_context, axis=1)

def generate_qa_pairs(row):
    qa_pairs = []
    drug_name = row['drug_name']
    context = row['context']
    questions_answers = [
        (f"What is {drug_name} used for?", row['indications'] or "Information not specified"),
        (f"What is the dosage for {drug_name}?", row['dosage'] or "Dosage information not specified"),
        (f"What are the side effects of {drug_name}?", row['side_effects'] or "Side effects information not specified"),
        (f"What are the warnings for {drug_name}?", row['warnings'] or "Warning information not specified"),
        (f"What are the active ingredients in {drug_name}?", row['active_ingredients'] or "Active ingredients not specified"),
    ]
    for question, answer in questions_answers:
        qa_pairs.append({
            'input_text': f"question: {question} context: {context}",
            'target_text': answer
        })
    return qa_pairs

all_qa_pairs = [pair for _, row in df.iterrows() for pair in generate_qa_pairs(row)]
qa_df = pd.DataFrame(all_qa_pairs)
print(f"Generated {len(qa_df)} QA pairs.")

# --- Section 3: Dataset Preparation ---
print("\n--- Section 3: Splitting data and creating datasets ---")

train_df, temp_df = train_test_split(qa_df, test_size=0.3, random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

print(f"Training samples: {len(train_df)}")
print(f"Validation samples: {len(val_df)}")
print(f"Test samples: {len(test_df)}")

class DrugQADataset(Dataset):
    def __init__(self, dataframe, tokenizer, model_type, max_length=512):
        self.data = dataframe
        self.tokenizer = tokenizer
        self.model_type = model_type
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data.iloc[idx]
        input_text = item['input_text']
        target_text = item['target_text']

        if self.model_type in ["t5", "flan-t5"]:
            inputs = self.tokenizer(input_text, max_length=self.max_length, padding='max_length', truncation=True, return_tensors="pt")
            targets = self.tokenizer(target_text, max_length=256, padding='max_length', truncation=True, return_tensors="pt")
            return {
                'input_ids': inputs['input_ids'].squeeze(),
                'attention_mask': inputs['attention_mask'].squeeze(),
                'labels': targets['input_ids'].squeeze()
            }
        else: # gpt2
            text = f"{input_text} Answer: {target_text}{self.tokenizer.eos_token}"
            encoding = self.tokenizer(text, max_length=self.max_length, padding='max_length', truncation=True, return_tensors="pt")
            return {
                'input_ids': encoding['input_ids'].squeeze(),
                'attention_mask': encoding['attention_mask'].squeeze(),
                'labels': encoding['input_ids'].squeeze()
            }

# --- Section 4: Training ---
print("\n--- Section 4: Manual Training Function ---")

def train_model_manual(model, train_dataset, model_name, tokenizer, num_epochs=5):
    print(f"\nStarting manual training for {model_name}...")
    
    # !! IMPORTANT: Batch size reduced to 2 for 4GB VRAM compatibility !!
    batch_size = 2
    print(f"Using batch size: {batch_size} (optimized for low VRAM)")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5) # Reduced learning rate for stability

    model.to(device)
    model.train()

    for epoch in range(num_epochs):
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} ({model_name})")
        for batch in progress_bar:
            optimizer.zero_grad()
            
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} average loss for {model_name}: {avg_loss:.4f}")

    # Save the trained model
    save_directory = f'./{model_name}-drug-qa-local'
    model.save_pretrained(save_directory)
    tokenizer.save_pretrained(save_directory)
    print(f"{model_name} training completed and model saved to {save_directory}")
    
    return model

# Train T5
torch.cuda.empty_cache()
t5_tokenizer = T5Tokenizer.from_pretrained("t5-small")
t5_train_dataset = DrugQADataset(train_df, t5_tokenizer, "t5")
t5_model = T5ForConditionalGeneration.from_pretrained("t5-small")
train_model_manual(t5_model, t5_train_dataset, "t5", t5_tokenizer)
del t5_model 
torch.cuda.empty_cache()

# Train GPT-2 with LoRA
torch.cuda.empty_cache()
gpt2_tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
gpt2_tokenizer.pad_token = gpt2_tokenizer.eos_token
gpt2_train_dataset = DrugQADataset(train_df, gpt2_tokenizer, "gpt2")
gpt2_model = GPT2LMHeadModel.from_pretrained("gpt2")
lora_config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=32, lora_dropout=0.1, target_modules=["c_attn", "c_proj", "c_fc"])
gpt2_model = get_peft_model(gpt2_model, lora_config)
gpt2_model.print_trainable_parameters()
train_model_manual(gpt2_model, gpt2_train_dataset, "gpt2-lora", gpt2_tokenizer)
del gpt2_model
torch.cuda.empty_cache()

# Train FLAN-T5
torch.cuda.empty_cache()
flan_t5_tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
flan_t5_train_dataset = DrugQADataset(train_df, flan_t5_tokenizer, "flan-t5")
flan_t5_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
train_model_manual(flan_t5_model, flan_t5_train_dataset, "flan-t5", flan_t5_tokenizer)
del flan_t5_model
torch.cuda.empty_cache()

print("\n✅ All models have been trained and saved.")


# --- Section 5: Evaluation ---
print("\n--- Section 5: Evaluating models ---")

def calculate_similarity_score(pred, ref):
    pred_words = set(pred.lower().split())
    ref_words = set(ref.lower().split())
    if not ref_words: return 0.0
    overlap = len(pred_words.intersection(ref_words))
    return overlap / len(ref_words)

def evaluate_model(model, tokenizer, test_dataset, model_type):
    model.eval()
    model.to(device)
    scores, response_times, predictions = [], [], []

    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    for batch in tqdm(test_loader, desc=f"Evaluating {model_type}"):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        ref_text = test_dataset.data.iloc[len(predictions)]['target_text']

        start_time = time.time()
        with torch.no_grad():
            if model_type in ["t5", "flan-t5"]:
                outputs = model.generate(input_ids, attention_mask=attention_mask, max_new_tokens=128, num_beams=4)
                # --- FIX IS HERE ---
                # Decode the first sequence in the batch
                prediction = tokenizer.decode(outputs[0], skip_special_tokens=True)
            else: # gpt2
                input_text = test_dataset.data.iloc[len(predictions)]['input_text']
                outputs = model.generate(input_ids, max_new_tokens=128, num_beams=4, pad_token_id=tokenizer.eos_token_id)
                # The GPT-2 logic was already correct
                full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
                prediction = full_output.replace(input_text, "").replace("Answer:", "").strip()

        response_times.append(time.time() - start_time)
        scores.append(calculate_similarity_score(prediction, ref_text))
        predictions.append(prediction)

    return {'avg_similarity': np.mean(scores), 'avg_response_time': np.mean(response_times), 'predictions': predictions, 'similarity_scores': scores}

# Evaluate all models by loading their fine-tuned versions
model_results = {}
model_configs = {
    "T5": ("t5", T5ForConditionalGeneration, T5Tokenizer, './t5-drug-qa-local'),
    "GPT-2 + LoRA": ("gpt2", GPT2LMHeadModel, GPT2Tokenizer, './gpt2-lora-drug-qa-local'),
    "FLAN-T5": ("flan-t5", AutoModelForSeq2SeqLM, AutoTokenizer, './flan-t5-drug-qa-local')
}

for name, (model_type, model_class, tokenizer_class, path) in model_configs.items():
    print(f"\nLoading and evaluating {name} from {path}")
    torch.cuda.empty_cache()
    model = model_class.from_pretrained(path)
    tokenizer = tokenizer_class.from_pretrained(path)
    if model_type == "gpt2": tokenizer.pad_token = tokenizer.eos_token
    
    test_dataset = DrugQADataset(test_df, tokenizer, model_type)
    model_results[name] = evaluate_model(model, tokenizer, test_dataset, model_type)
    del model
    torch.cuda.empty_cache()


# --- Section 6: Results Visualization and Summary ---
print("\n--- Section 6: Generating results summary and visualization ---")

# Extract results for easier access
t5_results = model_results["T5"]
gpt2_results = model_results["GPT-2 + LoRA"]
flan_t5_results = model_results["FLAN-T5"]

plt.style.use('seaborn-v0_8-darkgrid')
plt.figure(figsize=(15, 12))
models = list(model_results.keys())
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

# Plot 1: Accuracy
plt.subplot(2, 2, 1)
scores = [res['avg_similarity'] for res in model_results.values()]
bars = plt.bar(models, scores, color=colors, alpha=0.8)
plt.ylabel('Average Similarity Score')
plt.title('Model Accuracy Comparison')
plt.ylim(0, max(scores) * 1.2 if scores else 1)
for bar, score in zip(bars, scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f'{score:.3f}', ha='center', va='bottom', fontweight='bold')

# Plot 2: Speed
plt.subplot(2, 2, 2)
times = [res['avg_response_time'] for res in model_results.values()]
bars = plt.bar(models, times, color=colors, alpha=0.8)
plt.ylabel('Average Response Time (s)')
plt.title('Inference Speed Comparison')
plt.ylim(0, max(times) * 1.2 if times else 1)
for bar, time_val in zip(bars, times):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f'{time_val:.3f}s', ha='center', va='bottom', fontweight='bold')

# Plot 3: Distribution
plt.subplot(2, 2, 3)
for name, res in model_results.items():
    sns.kdeplot(res['similarity_scores'], label=name, fill=True, alpha=0.6)
plt.xlabel('Similarity Score')
plt.ylabel('Density')
plt.title('Similarity Score Distribution')
plt.legend()

# Plot 4: Summary Table
plt.subplot(2, 2, 4)
plt.axis('off')
summary_data = [['Metric'] + models]
summary_data.append(['Avg Similarity'] + [f"{res['avg_similarity']:.3f}" for res in model_results.values()])
summary_data.append(['Avg Time (s)'] + [f"{res['avg_response_time']:.3f}" for res in model_results.values()])
table = plt.table(cellText=summary_data, loc='center', cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1, 1.8)
plt.title('Performance Summary', y=0.7, fontsize=16)

plt.tight_layout()
plt.savefig('model_comparison_results.png', dpi=300)
print("\nResults plot saved to 'model_comparison_results.png'")

# --- Section 7: Final Comparison and Winner Determination ---
print("\n" + "="*50)
print("FINAL COMPARISON & WINNER")
print("="*50)

performance_scores = {name: res['avg_similarity'] / res['avg_response_time'] for name, res in model_results.items()}
accuracy_scores = {name: res['avg_similarity'] for name, res in model_results.items()}
speed_scores = {name: res['avg_response_time'] for name, res in model_results.items()}

accuracy_winner = max(accuracy_scores, key=accuracy_scores.get)
speed_winner = min(speed_scores, key=speed_scores.get)
overall_winner = max(performance_scores, key=performance_scores.get)

print("📊 ACCURACY (Similarity Score):")
for model, score in accuracy_scores.items(): print(f"   - {model}: {score:.4f}")
print(f"   🏆 Winner: {accuracy_winner}")

print("\n⚡ SPEED (Inference Time):")
for model, score in speed_scores.items(): print(f"   - {model}: {score:.4f}s")
print(f"   🏆 Winner: {speed_winner}")

print(f"\n🎯 OVERALL PERFORMANCE (Accuracy / Time):")
for model, score in performance_scores.items(): print(f"   - {model}: {score:.4f}")
print(f"   🏆 OVERALL WINNER: {overall_winner}")

# Save comprehensive results to JSON
results_summary = {
    'timestamp': datetime.now().isoformat(),
    'model_performance': {name: {
        'accuracy': res['avg_similarity'],
        'response_time': res['avg_response_time'],
        'performance_score': performance_scores[name]
    } for name, res in model_results.items()},
    'winners': {'accuracy': accuracy_winner, 'speed': speed_winner, 'overall': overall_winner}
}

with open('drug_qa_model_comparison_local.json', 'w') as f:
    json.dump(results_summary, f, indent=4)
print("\nFull results summary saved to 'drug_qa_model_comparison_local.json'")

print("\n🎉 All tasks completed successfully!")