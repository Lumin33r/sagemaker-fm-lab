import pandas as pd
import numpy as np

# Configuration
NUM_USERS = 100
NUM_ITEMS = 50
NUM_INTERACTIONS = 500

np.random.seed(42)

users = np.random.randint(1, NUM_USERS + 1, NUM_INTERACTIONS)
items = np.random.randint(1, NUM_ITEMS + 1, NUM_INTERACTIONS)
ratings = np.random.randint(1, 6, NUM_INTERACTIONS)

df = pd.DataFrame({'user_id': users, 'item_id': items, 'rating': ratings})
df = df.drop_duplicates(subset=['user_id', 'item_id'], keep='first')

print(f"Interactions after deduplication: {len(df)}")
print(f"Unique users: {df['user_id'].nunique()}")
print(f"Unique items: {df['item_id'].nunique()}")

df.to_csv('user_item_interactions.csv', index=False)
print("\nSaved user_item_interactions.csv")
