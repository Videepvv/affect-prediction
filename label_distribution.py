import pandas as pd
import os

def get_label_distribution(directory):
    files = [f for f in os.listdir(directory) if f.endswith('_preprocessed.csv')]
    
    for file in files:
        print(f"File: {file}")
        df = pd.read_csv(os.path.join(directory, file))
        
        label_columns = ['label1', 'label2', 'label3']
        
        for col in label_columns:
            if col in df.columns:
                print(f"Distribution for {col}:")
                print(df[col].value_counts())
        print("-" * 30)

if __name__ == "__main__":
    data_directory = '/home/videep/research/affect-prediction/data'
    get_label_distribution(data_directory)
