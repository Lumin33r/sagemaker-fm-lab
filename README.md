# Factorization Machines Lab - Technical Summary

**Audience**: Junior Data Scientists
**Lab Location**: `practice/w18d3/sagemaker-fm-lab/`

---

## 1. Overview

This lab demonstrates building a **recommendation system** using AWS SageMaker's **Factorization Machines (FM)** algorithm. We predict user ratings for items they haven't interacted with yet.

### What We Built

- A collaborative filtering model that predicts ratings (1-5) for user-item pairs
- Deployed as a real-time inference endpoint on AWS SageMaker
- End-to-end pipeline: data prep → training → deployment → inference

---

## 2. Why Factorization Machines?

### The Problem

We have **sparse** user-item interaction data. Most users haven't rated most items. Traditional regression fails because:

- High-dimensional feature space (users + items)
- Very few non-zero entries per sample
- Need to learn **latent factors** that capture user preferences and item characteristics

### Why FM is the Right Choice

| Aspect                   | Why FM Works                                                       |
| ------------------------ | ------------------------------------------------------------------ |
| **Sparse Data**          | FM handles extremely sparse matrices efficiently                   |
| **Feature Interactions** | Automatically learns pairwise feature interactions                 |
| **Latent Factors**       | Decomposes interactions into low-rank representations              |
| **Scalability**          | Linear complexity O(k\*n) where k=factors, n=features              |
| **Cold Start**           | Can incorporate side features (user demographics, item attributes) |

### The Math (Simplified)

FM predicts a rating as:

```
ŷ = w₀ + Σ wᵢxᵢ + Σ Σ <vᵢ, vⱼ> xᵢxⱼ
         i       i j>i
```

Where:

- `w₀` = global bias
- `wᵢ` = linear feature weights
- `<vᵢ, vⱼ>` = dot product of latent factor vectors (the magic!)

The latent vectors `v` learn that "User 42 likes action movies" and "Item 7 is an action movie" without explicit labels.

---

## 3. Data Pipeline

### 3.1 Raw Data Generation (`prepare_fm_data.py`)

```
user_item_interactions.csv
├── 468 interactions (after deduplication)
├── 100 unique users (IDs: 1-100)
├── 50 unique items (IDs: 1-50)
└── Ratings: 1-5 scale
```

**Sample:**

```csv
user_id,item_id,rating
52,12,2
93,26,1
15,16,4
```

### 3.2 Feature Engineering (`convert_to_libfm.py`)

**Key Insight**: Users and items share the same feature space using **one-hot encoding with offset**.

```
Feature Space Layout (150 total features):
├── Features 1-100:   User one-hot encodings
└── Features 101-150: Item one-hot encodings (offset by num_users)

Example: User 52 rating Item 12
├── User 52 → feature index 52 = 1
├── Item 12 → feature index 12 + 100 = 112 = 1
└── All other features = 0
```

**libfm format**: `rating feature_idx:value feature_idx:value`

```
2 52:1 112:1    # User 52, Item 12, Rating 2
```

**Train/Validation Split**: 80/20 random split (374 train, 94 validation)

### 3.3 Format Conversion (`convert_data.py`)

**Why Convert?** SageMaker FM requires **RecordIO-Protobuf** format, not text.

```
libfm (sparse text) → Dense NumPy arrays → RecordIO-Protobuf (binary)
```

**Process:**

1. Parse libfm sparse format
2. Expand to dense 150-dimensional vectors
3. Serialize with `write_numpy_to_dense_tensor()`
4. Upload to S3

**No normalization needed** - features are binary (0 or 1), labels are ordinal ratings.

---

## 4. AWS Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              AWS Cloud (us-west-2)                          │
│                                                                             │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                            S3 Bucket                                  │   │
│  │                    (troys-bigbucket-west2)                           │   │
│  │                                                                       │   │
│  │   fm-lab/                                                            │   │
│  │   ├── train/train.protobuf         ◄── Training data                 │   │
│  │   ├── validation/validation.protobuf ◄── Validation data             │   │
│  │   └── models/                                                        │   │
│  │       └── factorization-machines-*/                                  │   │
│  │           └── output/model.tar.gz  ◄── Trained model artifact        │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                          │                    ▲                             │
│                          │ Read               │ Write                       │
│                          ▼                    │                             │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                      SageMaker Training Job                          │   │
│  │                     (ml.m5.xlarge instance)                          │   │
│  │                                                                       │   │
│  │   ┌─────────────────────────────────────────────────────────────┐    │   │
│  │   │  Factorization Machines Container                           │    │   │
│  │   │  (174872318107.dkr.ecr.us-west-2.amazonaws.com/             │    │   │
│  │   │   factorization-machines:1)                                  │    │   │
│  │   │                                                              │    │   │
│  │   │  Hyperparameters:                                           │    │   │
│  │   │  • feature_dim: 150                                         │    │   │
│  │   │  • num_factors: 16                                          │    │   │
│  │   │  • predictor_type: regressor                                │    │   │
│  │   │  • epochs: 20                                               │    │   │
│  │   └─────────────────────────────────────────────────────────────┘    │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                    │                                        │
│                                    │ Deploy                                 │
│                                    ▼                                        │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                      SageMaker Endpoint                              │   │
│  │                   (fm-recommendations)                               │   │
│  │                   (ml.m5.large instance)                             │   │
│  │                                                                       │   │
│  │   Input:  JSON {"instances": [{"features": [0,0,...,1,...,0,1,...]}]}│   │
│  │   Output: JSON {"predictions": [{"score": 3.69}]}                    │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                    ▲                                        │
│                                    │ HTTPS (invoke_endpoint)               │
└────────────────────────────────────│────────────────────────────────────────┘
                                     │
┌────────────────────────────────────│────────────────────────────────────────┐
│                          Local Environment                                  │
│                                                                             │
│   ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐        │
│   │ prepare_fm_data │───▶│ convert_to_libfm│───▶│  convert_data   │        │
│   │      .py        │    │      .py        │    │      .py        │        │
│   │                 │    │                 │    │                 │        │
│   │ Generate CSV    │    │ Create libfm    │    │ → Protobuf      │        │
│   │ user-item data  │    │ sparse format   │    │ → Upload S3     │        │
│   └─────────────────┘    └─────────────────┘    └─────────────────┘        │
│                                                          │                  │
│                                                          ▼                  │
│   ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐        │
│   │ test_endpoint   │◀───│deploy_fm_endpoint│◀───│ train_fm_model  │        │
│   │      .py        │    │      .py        │    │      .py        │        │
│   │                 │    │                 │    │                 │        │
│   │ Invoke endpoint │    │ Create endpoint │    │ Launch training │        │
│   │ Get predictions │    │ from artifact   │    │ job on SageMaker│        │
│   └─────────────────┘    └─────────────────┘    └─────────────────┘        │
│                                                                             │
│   IAM Role: arn:aws:iam::388691194728:role/SageMakerExecutionRole          │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 5. Model Training Details

### Hyperparameters Explained

| Parameter        | Value     | Purpose                                   |
| ---------------- | --------- | ----------------------------------------- |
| `feature_dim`    | 150       | Total features (100 users + 50 items)     |
| `num_factors`    | 16        | Latent vector dimensionality              |
| `predictor_type` | regressor | Output continuous ratings (vs classifier) |
| `epochs`         | 20        | Training iterations                       |
| `bias_lr`        | 0.1       | Learning rate for global bias             |
| `linear_lr`      | 0.001     | Learning rate for linear weights          |
| `factors_lr`     | 0.0001    | Learning rate for latent factors          |
| `bias_wd`        | 0.01      | Weight decay (L2) for bias                |
| `linear_wd`      | 0.001     | Weight decay for linear weights           |
| `factors_wd`     | 0.00001   | Weight decay for factors                  |

**Why different learning rates?** The bias, linear, and factor components have different magnitudes and learning dynamics. Factors need slower learning to avoid overfitting.

### Training Workflow

```
1. SageMaker provisions ml.m5.xlarge instance
2. Pulls FM container from ECR
3. Downloads data from S3
4. Runs 20 epochs of training
5. Saves model.tar.gz back to S3
6. Terminates instance
```

---

## 6. Endpoint Details

### Deployment Configuration

- **Endpoint Name**: `fm-recommendations`
- **Instance Type**: `ml.m5.large`
- **Instance Count**: 1 (can scale for production)

### Request Format

```json
{
  "instances": [
    {
      "features": [0, 0, ..., 1, ..., 0, 0, 1, ..., 0]
    }
  ]
}
```

- 150-element array
- Index `user_id` = 1
- Index `item_id + 100` = 1
- All others = 0

### Response Format

```json
{
  "predictions": [{ "score": 3.69 }]
}
```

### Invocation (Python)

```python
import boto3
import json

runtime = boto3.client('sagemaker-runtime', region_name='us-west-2')
response = runtime.invoke_endpoint(
    EndpointName='fm-recommendations',
    ContentType='application/json',
    Body=json.dumps({"instances": [{"features": feature_vector}]})
)
result = json.loads(response['Body'].read().decode())
predicted_rating = result['predictions'][0]['score']
```

---

## 7. Results Analysis

### Test Results

```
[Test 1] Users with interaction history
  User  80 + Item  27 | Actual: 4 | Predicted: 3.69  ← Close!
  User  55 + Item   7 | Actual: 2 | Predicted: 3.25  ← Reasonable
  User  99 + Item  26 | Actual: 3 | Predicted: 3.49  ← Close!
  User  68 + Item  15 | Actual: 5 | Predicted: 5.02  ← Very close!
  User  36 + Item  50 | Actual: 1 | Predicted: 0.33  ← Captured low rating!
```

### Model Performance

- Predictions track actual ratings reasonably well
- Captures both high (5 → 5.02) and low (1 → 0.33) ratings
- Average error ~0.5-1 rating point (acceptable for recommendations)

### Cold Start Behavior

```
[Test 2] Cold start — user not seen during training
  User 31 + Item 1  | Predicted: 11.68  ← Wild!
  User 31 + Item 5  | Predicted: -3.39  ← Negative (impossible)
  User 31 + Item 10 | Predicted: 6.47   ← Out of range
```

**Why?** User 31 has minimal training signal. The model has no latent factors for this user, so predictions are unreliable. Solutions:

- Collect more data
- Use content-based features
- Fallback to popularity-based recommendations

---

## 8. File Reference

| File                    | Purpose                                          |
| ----------------------- | ------------------------------------------------ |
| `prepare_fm_data.py`    | Generate synthetic user-item-rating data         |
| `convert_to_libfm.py`   | Convert to libfm sparse format + train/val split |
| `convert_data.py`       | Convert to RecordIO-Protobuf + upload to S3      |
| `train_fm_model.py`     | Launch SageMaker training job                    |
| `deploy_fm_endpoint.py` | Deploy model to real-time endpoint               |
| `test_endpoint.py`      | Test inference with sample queries               |
| `feature_dim.txt`       | Stores feature dimension (150)                   |
| `model_artifact.txt`    | S3 path to trained model                         |
| `training_job_name.txt` | SageMaker training job ID                        |

---

## 9. Cost Considerations

| Resource                | Cost (approx) | Duration     |
| ----------------------- | ------------- | ------------ |
| Training (ml.m5.xlarge) | ~$0.23/hr     | ~5 minutes   |
| Endpoint (ml.m5.large)  | ~$0.12/hr     | **Ongoing!** |
| S3 Storage              | ~$0.023/GB/mo | Minimal      |

**⚠️ Always delete endpoints when not in use:**

```bash
aws sagemaker delete-endpoint --endpoint-name fm-recommendations --region us-west-2
```

---

## 10. Key Takeaways

1. **FM excels at sparse, high-dimensional data** like user-item matrices
2. **Feature engineering is crucial** - proper user/item indexing makes or breaks the model
3. **Data format matters** - SageMaker requires RecordIO-Protobuf, not CSV or libfm
4. **Separate learning rates** for bias/linear/factors prevents overfitting
5. **Cold start is real** - new users/items need special handling
6. **Endpoints cost money** - delete when done experimenting
