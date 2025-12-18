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
from datasets import Dataset as HFDataset
import warnings
warnings.filterwarnings('ignore')

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

class DrugDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512):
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

def load_and_preprocess_data():
    """Load and preprocess the drug data - focusing on common drugs"""
    print("Loading drug data...")
    
    # Load your CSV file
    df = pd.read_csv('drugs_data (1).csv')
    
    # Check the actual structure of your data
    print(f"Original dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Let's see what's actually in the file
    print("\nFirst few rows:")
    print(df.head())
    
    # If the file has multiple rows per drug, we need to handle it differently
    # Let's check for duplicate drug names
    drug_counts = df['drug_name'].value_counts()
    print(f"\nNumber of unique drugs: {len(drug_counts)}")
    print("Drugs with most entries:")
    print(drug_counts.head(20))
    
    # For now, let's work with a subset of common drugs
    # First, let's see what drugs we actually have substantial data for
    common_drugs = drug_counts[drug_counts >= 1].index.tolist()  # All drugs with at least 1 entry
    
    print(f"\nWorking with {len(common_drugs)} drugs")
    
    # Filter dataframe to only include drugs with sufficient data
    df_filtered = df[df['drug_name'].isin(common_drugs)].copy()
    
    # Combine all text columns to create comprehensive drug descriptions
    text_columns = ['dosage', 'active_ingredients', 'indications', 'side_effects', 
                   'warnings', 'precautions', 'contraindications', 'drug_interactions']
    
    df_filtered['combined_text'] = "Drug: " + df_filtered['drug_name']
    
    for col in text_columns:
        if col in df_filtered.columns:
            df_filtered['combined_text'] += ". " + col.capitalize() + ": " + df_filtered[col].fillna('')
    
    # Use drug names as labels
    label_encoder = LabelEncoder()
    df_filtered['label'] = label_encoder.fit_transform(df_filtered['drug_name'])
    
    print(f"Final dataset size: {len(df_filtered)}")
    print(f"Number of drug classes: {len(label_encoder.classes_)}")
    
    # If we still have the stratification issue, let's do manual splitting
    if len(df_filtered) < 2:
        raise ValueError("Not enough data for training. Please check your dataset.")
    
    return df_filtered['combined_text'].tolist(), df_filtered['label'].tolist(), label_encoder, df_filtered

def simple_train_test_split(texts, labels, test_size=0.2):
    """Simple train-test split without stratification"""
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
    # Load data
    texts, labels, label_encoder, df_filtered = load_and_preprocess_data()
    
    print(f"Label classes: {label_encoder.classes_}")
    print(f"Number of samples: {len(texts)}")
    
    # Use simple split to avoid stratification issues
    train_texts, val_texts, train_labels, val_labels = simple_train_test_split(
        texts, labels, test_size=0.2
    )
    
    print(f"Training samples: {len(train_texts)}")
    print(f"Validation samples: {len(val_texts)}")
    
    # Load BioBERT tokenizer and model
    model_name = "dmis-lab/biobert-v1.1"
    print(f"Loading {model_name}...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # If we have too many classes for the available data, let's limit the number of classes
    num_classes = len(label_encoder.classes_)
    print(f"Number of classes: {num_classes}")
    
    # For large number of classes with limited data, consider reducing classes
    if num_classes > 50 and len(train_texts) < 100:
        print("Warning: Many classes with limited data. Consider reducing the number of drug classes.")
        # Let's proceed but be aware of potential overfitting
    
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_classes,
        ignore_mismatched_sizes=True
    )
    
    # Create datasets
    train_dataset = DrugDataset(train_texts, train_labels, tokenizer)
    val_dataset = DrugDataset(val_texts, val_labels, tokenizer)
    
    # Training arguments optimized for 4GB GPU
    training_args = TrainingArguments(
        output_dir='./biobert-drug-classifier',
        num_train_epochs=10,
        per_device_train_batch_size=2,  # Further reduced for many classes
        per_device_eval_batch_size=2,
        warmup_steps=50,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=30,
        save_strategy="steps",
        save_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        fp16=True,
        dataloader_pin_memory=False,
        gradient_accumulation_steps=4,  # Increased for stability
        report_to=None,
        save_total_limit=2,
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
        trainer.train()
        
        # Save the model
        trainer.save_model("./fine-tuned-biobert-drugs")
        tokenizer.save_pretrained("./fine-tuned-biobert-drugs")
        
        # Save label encoder information
        import json
        with open("./fine-tuned-biobert-drugs/label_encoder.json", "w") as f:
            json.dump({
                'classes': label_encoder.classes_.tolist(),
                'drug_counts': df_filtered['drug_name'].value_counts().to_dict()
            }, f)
        
        print("Training completed! Model saved to './fine-tuned-biobert-drugs'")
        
    except Exception as e:
        print(f"Training failed: {e}")
        print("This might be due to too many classes with insufficient data.")
        print("Consider creating a smaller dataset with more common drugs.")

if __name__ == "__main__":
    main()