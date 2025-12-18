import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter

def explore_data():
    df = pd.read_csv('drugs_data (1).csv')
    
    print("Dataset Overview:")
    print(f"Number of drugs: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    
    print("\nDrug Names:")
    for drug in df['drug_name'].unique():
        print(f" - {drug}")
    
    # Analyze text lengths
    df['text_length'] = df.apply(lambda row: len(str(row['dosage']) + str(row['indications']) + str(row['side_effects'])), axis=1)
    
    print(f"\nAverage text length: {df['text_length'].mean():.0f} characters")
    print(f"Max text length: {df['text_length'].max():.0f} characters")
    print(f"Min text length: {df['text_length'].min():.0f} characters")
    
    # Plot distribution
    plt.figure(figsize=(10, 6))
    plt.hist(df['text_length'], bins=20, alpha=0.7, color='skyblue')
    plt.xlabel('Text Length (characters)')
    plt.ylabel('Frequency')
    plt.title('Distribution of Drug Text Lengths')
    plt.grid(True, alpha=0.3)
    plt.savefig('text_length_distribution.png')
    plt.close()
    
    print("\nSample combined text for aspirin:")
    sample_text = (
        f"Drug: {df.iloc[0]['drug_name']}. " +
        f"Dosage: {df.iloc[0]['dosage'][:200]}... " +
        f"Indications: {df.iloc[0]['indications'][:200]}..."
    )
    print(sample_text)

if __name__ == "__main__":
    explore_data()