#!/bin/bash

echo "Generating training data..."
python3 generate_data.py

echo "Deploying to SageMaker..."
terraform init
terraform apply -auto-approve

ENDPOINT_NAME=$(terraform output -raw endpoint_name)
aws sagemaker wait endpoint-in-service --endpoint-name $ENDPOINT_NAME --profile edii-ai-bot-1

echo "Testing endpoint in the code..."
python3 test_endpoint.py --endpoint-name $ENDPOINT_NAME --profile edii-ai-bot-1
