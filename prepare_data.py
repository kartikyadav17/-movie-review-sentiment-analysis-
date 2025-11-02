import pandas as pd

# Read the TSV file
print("Reading the training data...")
df = pd.read_csv('train.tsv', sep='\t')

# Convert to the format we need
data = pd.DataFrame({
    'text': df['Phrase'],
    'label': (df['Sentiment'] > 2).astype(int)  # Convert to binary sentiment (0 for negative, 1 for positive)
})

# Save as CSV for our sentiment analysis
print("Saving the processed data...")
data.to_csv('Train.csv', index=False)
print("Data preparation completed!")