import boto3
import os

s3 = boto3.client('s3')
bucket = os.environ.get('S3_BUCKET', 'your-bucket-name')

s3.upload_file('train.libfm', bucket, 'fm-lab/train/train.libfm')
s3.upload_file('validation.libfm', bucket, 'fm-lab/validation/validation.libfm')

print(f"Uploaded to s3://{bucket}/fm-lab/")
