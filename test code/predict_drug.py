import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np
import json
import os

class DrugPredictor:
    def __init__(self, model_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        try:
            # Load tokenizer and model from local directory
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True)
            self.model.to(self.device)
            self.model.eval()
            
            # Load label encoder info
            label_file = os.path.join(model_path, "label_encoder.json")
            if os.path.exists(label_file):
                with open(label_file, 'r') as f:
                    label_info = json.load(f)
                    self.drug_names = label_info['classes']
                    print(f"Loaded {len(self.drug_names)} drug classes from training")
            else:
                # Fallback to common drugs
                self.drug_names = [
                    'aspirin', 'ibuprofen', 'naproxen', 'acetaminophen', 'celecoxib',
                    'meloxicam', 'diclofenac', 'indomethacin', 'ketorolac', 'nabumetone',
                    'etodolac', 'oxaprozin', 'piroxicam', 'sulindac'
                ]
                print(f"Using default {len(self.drug_names)} drug classes")
            
            print(f"Model loaded successfully with {len(self.drug_names)} drug classes")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def predict(self, text, max_length=256):
        """Predict drug based on description"""
        try:
            inputs = self.tokenizer(
                text,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt"
            )
            
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
            
            probs = predictions.cpu().numpy()[0]
            top_idx = np.argmax(probs)
            
            # Get top 3 predictions
            top_3_indices = np.argsort(probs)[-3:][::-1]
            top_3_predictions = {self.drug_names[i]: float(probs[i]) for i in top_3_indices}
            
            return {
                'predicted_drug': self.drug_names[top_idx],
                'confidence': float(probs[top_idx]),
                'top_predictions': top_3_predictions
            }
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return {
                'predicted_drug': 'Unknown',
                'confidence': 0.0,
                'top_predictions': {}
            }

def main():
    # Load the trained model
    model_path = "./biobert_drug_model"
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Please train the model first.")
        print("Run: python finetune_focused_biobert.py")
        return
    
    try:
        predictor = DrugPredictor(model_path)
        
        # Example queries for common drugs
        test_queries = [
            "Pain reliever and fever reducer that can cause stomach bleeding. Used for headaches, muscle aches, and reducing inflammation. Should not be used in children with viral infections.",
            "Common over-the-counter NSAID for pain and inflammation. Used for headaches, dental pain, and menstrual cramps. Can cause stomach upset and should be taken with food.",
            "Anti-inflammatory drug used for arthritis pain. Taken once daily. Has warnings about cardiovascular risks and gastrointestinal bleeding.",
            "Non-NSAID pain reliever for headaches and fever. Can cause liver damage in high doses. Often combined with other medications in cold remedies.",
            "Topical gel for arthritis pain in hands, wrists, elbows, feet, ankles, and knees. Applied to skin and can cause local reactions.",
            "Strong prescription NSAID for acute pain. Used for short-term management after surgery. Has warnings about kidney damage and bleeding risks.",
            "COX-2 selective inhibitor for arthritis pain. Has fewer gastrointestinal side effects but cardiovascular warnings.",
            "Long-acting NSAID taken once or twice daily for chronic pain conditions like osteoarthritis and rheumatoid arthritis."
        ]
        
        print("\n" + "="*70)
        print("DRUG CLASSIFICATION PREDICTIONS")
        print("="*70)
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n📋 Query {i}: {query[:80]}...")
            result = predictor.predict(query)
            
            print(f"🎯 Predicted drug: {result['predicted_drug']}")
            print(f"📊 Confidence: {result['confidence']:.3f}")
            print("🏆 Top predictions:")
            for drug, conf in result['top_predictions'].items():
                print(f"   • {drug}: {conf:.3f}")
                
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()