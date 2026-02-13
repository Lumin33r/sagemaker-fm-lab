"""
Convert libfm format to RecordIO-Protobuf for SageMaker Factorization Machines.

libfm format: label feature_idx:value feature_idx:value ...
RecordIO-Protobuf: Binary format required by SageMaker FM algorithm
"""

import boto3
import numpy as np
import io
import os
from sagemaker.amazon.common import write_numpy_to_dense_tensor

def parse_libfm_file(filepath, feature_dim):
    """Parse libfm sparse format into dense numpy arrays."""
    labels = []
    features = []

    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue

            # First value is the label
            label = float(parts[0])
            labels.append(label)

            # Rest are feature_idx:value pairs
            row = np.zeros(feature_dim, dtype=np.float32)
            for pair in parts[1:]:
                idx, val = pair.split(':')
                idx = int(idx)
                if idx < feature_dim:
                    row[idx] = float(val)

            features.append(row)

    return np.array(features, dtype=np.float32), np.array(labels, dtype=np.float32)

def convert_to_protobuf(features, labels):
    """Convert numpy arrays to RecordIO-Protobuf format."""
    buf = io.BytesIO()
    write_numpy_to_dense_tensor(buf, features, labels)
    buf.seek(0)
    return buf

def upload_to_s3(buf, bucket, key):
    """Upload buffer to S3."""
    s3 = boto3.client('s3')
    s3.put_object(Bucket=bucket, Key=key, Body=buf.getvalue())
    print(f"Uploaded to s3://{bucket}/{key}")

def main():
    # Configuration
    bucket = os.environ.get('S3_BUCKET', 'your-bucket-name')

    # Load feature dimension
    with open('feature_dim.txt', 'r') as f:
        feature_dim = int(f.read().strip())
    print(f"Feature dimension: {feature_dim}")

    # Convert training data
    print("\nConverting training data...")
    train_features, train_labels = parse_libfm_file('train.libfm', feature_dim)
    print(f"  Shape: {train_features.shape}, Labels: {train_labels.shape}")
    print(f"  Label range: {train_labels.min()} - {train_labels.max()}")

    train_buf = convert_to_protobuf(train_features, train_labels)
    upload_to_s3(train_buf, bucket, 'fm-lab/train/train.protobuf')

    # Convert validation data
    print("\nConverting validation data...")
    val_features, val_labels = parse_libfm_file('validation.libfm', feature_dim)
    print(f"  Shape: {val_features.shape}, Labels: {val_labels.shape}")
    print(f"  Label range: {val_labels.min()} - {val_labels.max()}")

    val_buf = convert_to_protobuf(val_features, val_labels)
    upload_to_s3(val_buf, bucket, 'fm-lab/validation/validation.protobuf')

    print("\nConversion complete!")
    print(f"\nUpdate train_fm_model.py to use:")
    print(f"  train_data = 's3://{bucket}/fm-lab/train/train.protobuf'")
    print(f"  validation_data = 's3://{bucket}/fm-lab/validation/validation.protobuf'")

if __name__ == '__main__':
    main()
