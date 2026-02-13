import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv('user_item_interactions.csv')

# Item IDs are offset by the number of users so user and item
# indices don't collide in the same feature space.
# User 1 → feature index 1
# Item 1 → feature index (num_users + 1)
num_users = df['user_id'].max()

def to_libfm_line(row):
    user_idx = int(row['user_id'])
    item_idx = int(row['item_id']) + num_users
    rating = int(row['rating'])
    return f"{rating} {user_idx}:1 {item_idx}:1"

lines = df.apply(to_libfm_line, axis=1).tolist()

# Split 80/20
train_lines, val_lines = train_test_split(lines, test_size=0.2, random_state=42)

with open('train.libfm', 'w') as f:
    f.write('\n'.join(train_lines))

with open('validation.libfm', 'w') as f:
    f.write('\n'.join(val_lines))

print(f"Train:      {len(train_lines)} lines")
print(f"Validation: {len(val_lines)} lines")
print(f"\nSample lines from train.libfm:")
for line in train_lines[:5]:
    print(f"  {line}")
print()
feature_dim = num_users + df['item_id'].max()
print(f"Feature space size: {feature_dim} total features")
print(f"  (User features: 1 to {num_users})")
print(f"  (Item features: {num_users + 1} to {feature_dim})")

# Save feature_dim so the training script can use it directly
with open('feature_dim.txt', 'w') as f:
    f.write(str(feature_dim))
print(f"\nSaved feature_dim={feature_dim} to feature_dim.txt")
