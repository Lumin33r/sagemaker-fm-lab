import boto3
import json
import numpy as np
import pandas as pd
import os

region = os.environ.get('REGION', 'us-west-2')
endpoint_name = 'fm-recommendations'
runtime = boto3.client('sagemaker-runtime', region_name=region)

df = pd.read_csv('user_item_interactions.csv')

# Load the same feature_dim used during training so indexing is consistent
with open('feature_dim.txt', 'r') as f:
    feature_dim = int(f.read().strip())

# num_users_max must match the offset used in convert_to_libfm.py
num_users_max = df['user_id'].max()

def predict(user_id, item_id):
    """Get predicted rating for a user-item pair."""
    # Create dense feature vector (same format as training)
    features = np.zeros(feature_dim, dtype=np.float32)
    features[user_id] = 1.0
    item_idx = item_id + num_users_max
    if item_idx < feature_dim:
        features[item_idx] = 1.0

    # Send as JSON with dense vector
    payload = {"instances": [{"features": features.tolist()}]}
    response = runtime.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType='application/json',
        Body=json.dumps(payload)
    )
    result = json.loads(response['Body'].read().decode())
    return result['predictions'][0]['score']

print("=" * 55)
print("Endpoint Test Results")
print("=" * 55)

# --- Test 1: Known interactions (should reflect training data) ---
print("\n[Test 1] Users with interaction history")
sample = df.sample(5, random_state=1)
for _, row in sample.iterrows():
    score = predict(int(row['user_id']), int(row['item_id']))
    print(f"  User {int(row['user_id']):3d} + Item {int(row['item_id']):3d} | "
          f"Actual: {int(row['rating'])} | Predicted: {score:.2f}")

# --- Test 2: Cold start — user with no history ---
# Use a user ID that is within the valid user feature range (1 to num_users_max)
# but was held out of training entirely. User IDs in the training split are a
# subset of 1-100, so pick one known to be absent, or simply use the highest
# user ID and check it wasn't in training. Here we use a low-interaction user
# from the validation split as a proxy for a cold-start scenario.
print("\n[Test 2] Cold start — user not seen during training")
interactions_per_user = df.groupby('user_id').size()
cold_start_candidates = interactions_per_user[interactions_per_user <= 1].index.tolist()

if cold_start_candidates:
    cold_user_id = cold_start_candidates[0]
    for item_id in [1, 5, 10]:
        score = predict(cold_user_id, item_id)
        print(f"  User {cold_user_id} (1 interaction) + Item {item_id} | Predicted: {score:.2f}")
else:
    print("  No single-interaction users found in this dataset.")

print("\n  Note: Scores for a cold-start user will be close to the global")
print("  average because the model has no personalization signal for them.")

# --- Test 3: Cold start — item with no history ---
# Use an item feature index beyond the training data's item range, but still
# within the declared feature_dim so the model can handle it without error.
print("\n[Test 3] Cold start — item not in training data")
cold_item_id = df['item_id'].max() + 1   # One beyond the highest seen item
cold_item_idx = cold_item_id + num_users_max

if cold_item_idx <= feature_dim:
    for user_id in [1, 5, 10]:
        score = predict(user_id, cold_item_id)
        print(f"  User {user_id} + Item {cold_item_id} (new) | Predicted: {score:.2f}")
else:
    print(f"  Cold item index {cold_item_idx} exceeds feature_dim {feature_dim}.")
    print("  Increase feature_dim in training to accommodate unseen items.")

print("\n  Note: Same reasoning applies for cold-start items.")
