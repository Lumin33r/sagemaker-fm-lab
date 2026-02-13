import sagemaker
from sagemaker import get_execution_role, image_uris
import boto3
import os

bucket = os.environ.get('S3_BUCKET', 'your-bucket-name')
role_arn = os.environ.get('ROLE_ARN')
region = os.environ.get('REGION', 'us-west-2')

# Load model artifact from training step
with open('model_artifact.txt', 'r') as f:
    model_artifact = f.read().strip()

print(f"Deploying model: {model_artifact}")

boto_session = boto3.Session(region_name=region)
sess = sagemaker.Session(boto_session=boto_session)
role = role_arn or get_execution_role()
container = image_uris.retrieve('factorization-machines', region)

fm_model = sagemaker.model.Model(
    model_data=model_artifact,
    image_uri=container,
    role=role,
    sagemaker_session=sess
)

endpoint_name = 'fm-recommendations'
predictor = fm_model.deploy(
    initial_instance_count=1,
    instance_type='ml.m5.large',
    endpoint_name=endpoint_name
)

print(f"\nEndpoint deployed: {endpoint_name}")
