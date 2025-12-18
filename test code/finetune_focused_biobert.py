import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    TrainingArguments, 
    Trainer,
    EarlyStoppingCallback
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import numpy as np
import json
import os
import warnings
warnings.filterwarnings('ignore')

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
print(f"PyTorch version: {torch.__version__}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

class DrugDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def create_focused_dataset():
    """Create a focused dataset with common NSAIDs and pain relievers"""
    print("Creating focused dataset...")
    
    # Load original data
    df = pd.read_csv('drugs_data (1).csv')
    
    # Focus on common NSAIDs and pain relievers
    common_drugs = [
        'aspirin', 'ibuprofen', 'naproxen', 'acetaminophen', 'celecoxib',
        'meloxicam', 'diclofenac', 'indomethacin', 'ketorolac', 'nabumetone',
        'etodolac', 'oxaprozin', 'piroxicam', 'sulindac'
    ]
    
    # Filter for these common drugs
    df_focused = df[df['drug_name'].isin(common_drugs)].copy()
    
    print(f"Focused dataset shape: {df_focused.shape}")
    print("Drug distribution:")
    print(df_focused['drug_name'].value_counts())
    
    # If we don't have enough data for these drugs, use the most common ones from the dataset
    if len(df_focused) < 20:
        drug_counts = df['drug_name'].value_counts()
        top_drugs = drug_counts.head(15).index.tolist()  # Top 15 most common drugs
        df_focused = df[df['drug_name'].isin(top_drugs)].copy()
        print(f"Using top 15 drugs instead. New shape: {df_focused.shape}")
        print("Drug distribution:")
        print(df_focused['drug_name'].value_counts())
    
    return df_focused

def prepare_data(df):
    """Prepare the data for training"""
    
    # Combine text columns
    text_columns = ['dosage', 'active_ingredients', 'indications', 'side_effects', 
                   'warnings', 'precautions', 'contraindications', 'drug_interactions']
    
    df['combined_text'] = "Drug: " + df['drug_name']
    
    for col in text_columns:
        if col in df.columns:
            # Take first 150 characters to avoid overly long texts
            col_text = df[col].fillna('').astype(str).str[:150]
            df['combined_text'] += ". " + col.capitalize() + ": " + col_text
    
    # Use drug names as labels
    label_encoder = LabelEncoder()
    df['label'] = label_encoder.fit_transform(df['drug_name'])
    
    print(f"Final dataset size: {len(df)}")
    print(f"Drug classes ({len(label_encoder.classes_)}): {label_encoder.classes_}")
    
    return df['combined_text'].tolist(), df['label'].tolist(), label_encoder, df

def simple_train_test_split(texts, labels, test_size=0.2, random_state=42):
    """Simple train-test split without stratification"""
    np.random.seed(random_state)
    indices = list(range(len(texts)))
    np.random.shuffle(indices)
    
    split_idx = int(len(indices) * (1 - test_size))
    
    train_indices = indices[:split_idx]
    test_indices = indices[split_idx:]
    
    train_texts = [texts[i] for i in train_indices]
    train_labels = [labels[i] for i in train_indices]
    test_texts = [texts[i] for i in test_indices]
    test_labels = [labels[i] for i in test_indices]
    
    return train_texts, test_texts, train_labels, test_labels

def compute_metrics(eval_pred):
    """Compute metrics for evaluation"""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='weighted')
    accuracy = accuracy_score(labels, predictions)
    
    return {
        'accuracy': accuracy,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def main():
    # Create focused dataset
    df_focused = create_focused_dataset()
    
    if len(df_focused) < 10:
        print("Error: Not enough data for training. Please check your dataset.")
        return
    
    # Prepare data
    texts, labels, label_encoder, df_processed = prepare_data(df_focused)
    
    # Use simple split
    train_texts, val_texts, train_labels, val_labels = simple_train_test_split(
        texts, labels, test_size=0.2
    )
    
    print(f"Training samples: {len(train_texts)}")
    print(f"Validation samples: {len(val_texts)}")
    
    # Load BioBERT tokenizer and model
    model_name = "dmis-lab/biobert-v1.1"
    print(f"Loading {model_name}...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    num_classes = len(label_encoder.classes_)
    print(f"Number of classes: {num_classes}")
    
    # Load model
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_classes,
        ignore_mismatched_sizes=True
    )
    
    # Move model to GPU
    model.to(device)
    
    # Create datasets
    train_dataset = DrugDataset(train_texts, train_labels, tokenizer)
    val_dataset = DrugDataset(val_texts, val_labels, tokenizer)
    
    # Training arguments optimized for 4GB GPU
    training_args = TrainingArguments(
        output_dir='./biobert_drug_model',
        num_train_epochs=6,  # Reduced for faster training
        per_device_train_batch_size=2,  # Small batch for 4GB GPU
        per_device_eval_batch_size=2,
        warmup_steps=50,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=30,
        save_strategy="steps",
        save_steps=30,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        fp16=True,  # Mixed precision for memory efficiency
        dataloader_pin_memory=False,
        gradient_accumulation_steps=4,  # Accumulate gradients
        report_to=None,
        save_total_limit=2,
        remove_unused_columns=False,
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    
    # Start training
    print("Starting training...")
    try:
        # Clear GPU memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        trainer.train()
        
        # Save the model
        model_save_path = "./biobert_drug_model"
        trainer.save_model(model_save_path)
        tokenizer.save_pretrained(model_save_path)
        
        # Save label encoder information
        with open(os.path.join(model_save_path, "label_encoder.json"), "w") as f:
            json.dump({
                'classes': label_encoder.classes_.tolist(),
                'drug_counts': df_processed['drug_name'].value_counts().to_dict()
            }, f)
        
        print(f"Training completed! Model saved to '{model_save_path}'")
        
        # Print final metrics
        eval_results = trainer.evaluate()
        print("\nFinal evaluation results:")
        for key, value in eval_results.items():
            if isinstance(value, float):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")
            
    except Exception as e:
        print(f"Training failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()