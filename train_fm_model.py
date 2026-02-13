import sagemaker
from sagemaker import get_execution_role, image_uris
import boto3
import os

bucket = os.environ.get('S3_BUCKET', 'your-bucket-name')
role_arn = os.environ.get('ROLE_ARN')
region = os.environ.get('REGION', 'us-west-2')

boto_session = boto3.Session(region_name=region)
sess = sagemaker.Session(boto_session=boto_session)
role = role_arn or get_execution_role()

container = image_uris.retrieve('factorization-machines', region)
print(f"Container: {container}")

train_data = f's3://{bucket}/fm-lab/train/train.protobuf'
validation_data = f's3://{bucket}/fm-lab/validation/validation.protobuf'

# Load feature_dim calculated during data conversion
with open('feature_dim.txt', 'r') as f:
    feature_dim = int(f.read().strip())
print(f"Feature dimension: {feature_dim}")

fm = sagemaker.estimator.Estimator(
    container,
    role,
    instance_count=1,
    instance_type='ml.m5.xlarge',
    output_path=f's3://{bucket}/fm-lab/models/',
    sagemaker_session=sess
)

fm.set_hyperparameters(
    feature_dim=str(feature_dim),  # Loaded from conversion step — never hardcode this
    num_factors='16',              # Latent factor dimensionality
    predictor_type='regressor',
    epochs='20',
    bias_lr='0.1',
    linear_lr='0.001',
    factors_lr='0.0001',
    bias_wd='0.01',
    linear_wd='0.001',
    factors_wd='0.00001'
)

print("Starting training job...")
fm.fit({'train': train_data, 'validation': validation_data})

print(f"\nTraining complete.")
print(f"Model artifact: {fm.model_data}")
print(f"Job name: {fm.latest_training_job.name}")

# Save job name for deployment step
with open('training_job_name.txt', 'w') as f:
    f.write(fm.latest_training_job.name)
with open('model_artifact.txt', 'w') as f:
    f.write(fm.model_data)
