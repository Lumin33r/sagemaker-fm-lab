import pandas as pd

df = pd.read_csv('user_item_interactions.csv')

num_users = df['user_id'].nunique()
num_items = df['item_id'].nunique()
num_interactions = len(df)
total_possible = num_users * num_items
sparsity = 1 - (num_interactions / total_possible)

print("=" * 50)
print("Dataset Sparsity Report")
print("=" * 50)
print(f"Users:              {num_users}")
print(f"Items:              {num_items}")
print(f"Interactions:       {num_interactions}")
print(f"Possible pairs:     {total_possible:,}")
print(f"Sparsity:           {sparsity:.4%}")
print(f"Density:            {1 - sparsity:.4%}")
print()

# Per-user interaction distribution
interactions_per_user = df.groupby('user_id').size()
print("Interactions per user:")
print(f"  Min:    {interactions_per_user.min()}")
print(f"  Max:    {interactions_per_user.max()}")
print(f"  Median: {interactions_per_user.median():.1f}")
print(f"  Mean:   {interactions_per_user.mean():.1f}")
print()

# Identify cold-start candidates
cold_start_users = interactions_per_user[interactions_per_user <= 2]
print(f"Users with 2 or fewer interactions: {len(cold_start_users)} ({len(cold_start_users)/num_users:.0%} of users)")
print("These are your cold start candidates.")
