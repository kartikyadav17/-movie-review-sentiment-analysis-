from sklearn.datasets import fetch_20newsgroups
import pandas as pd

# Fetch sample data
dataset = fetch_20newsgroups(subset='train', categories=['rec.sport.baseball', 'sci.med'])
df = pd.DataFrame({
    'text': dataset.data,
    'label': [1 if x == 0 else 0 for x in dataset.target]
})
df.to_csv('Train.csv', index=False)
print("Dataset created successfully!")