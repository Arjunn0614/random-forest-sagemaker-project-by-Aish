terraform {
  required_version = ">= 1.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
  profile ="edii-ai-bot-1"
}

variable "aws_region" {
  default = "us-east-1"
}

variable "project_name" {
  default = "random-forest-predictor"
}

data "aws_caller_identity" "current" {}
data "aws_region" "current" {}

# S3 Bucket for model artifacts and data
resource "aws_s3_bucket" "ml_bucket" {
  bucket = "${var.project_name}-${data.aws_caller_identity.current.account_id}"
  
  force_destroy = true  # Allow bucket deletion even with objects
}

# Upload training data
resource "aws_s3_object" "training_data" {
  bucket = aws_s3_bucket.ml_bucket.id
  key    = "data/training_data.csv"
  source = "training_data.csv"
}

# Upload training script
resource "aws_s3_object" "training_script" {
  bucket = aws_s3_bucket.ml_bucket.id
  key    = "code/sourcedir.tar.gz"
  source = "sourcedir.tar.gz"
  
  depends_on = [null_resource.create_tar]
}

# Create tar file with training script
resource "null_resource" "create_tar" {
  provisioner "local-exec" {
    command = "tar -czf sourcedir.tar.gz sagemaker_train.py"
  }
  
  triggers = {
    script_hash = filemd5("sagemaker_train.py")
  }
}

# IAM Role for SageMaker
resource "aws_iam_role" "sagemaker_role" {
  name = "${var.project_name}-sagemaker-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action = "sts:AssumeRole"
      Effect = "Allow"
      Principal = {
        Service = "sagemaker.amazonaws.com"
      }
    }]
  })
}

resource "aws_iam_role_policy_attachment" "sagemaker_full_access" {
  role       = aws_iam_role.sagemaker_role.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSageMakerFullAccess"
}

resource "aws_iam_role_policy" "s3_access" {
  name = "${var.project_name}-s3-policy"
  role = aws_iam_role.sagemaker_role.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Action = [
        "s3:GetObject",
        "s3:PutObject",
        "s3:ListBucket"
      ]
      Resource = [
        aws_s3_bucket.ml_bucket.arn,
        "${aws_s3_bucket.ml_bucket.arn}/*"
      ]
    }]
  })
}

# Wait for IAM role to be ready
resource "null_resource" "wait_for_role" {
  provisioner "local-exec" {
    command = "sleep 10"
  }
  
  depends_on = [
    aws_iam_role_policy_attachment.sagemaker_full_access,
    aws_iam_role_policy.s3_access
  ]
}

# SageMaker Training Job
resource "null_resource" "training_job" {
  provisioner "local-exec" {
    command = <<EOF
export JOB_NAME=${var.project_name}-${formatdate("YYYYMMDDhhmmss", timestamp())}
echo "Creating training job: $JOB_NAME"
aws sagemaker create-training-job \
  --training-job-name $JOB_NAME \
  --role-arn ${aws_iam_role.sagemaker_role.arn} \
  --algorithm-specification TrainingImage=683313688378.dkr.ecr.${var.aws_region}.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3,TrainingInputMode=File \
  --input-data-config '[{"ChannelName":"train","DataSource":{"S3DataSource":{"S3DataType":"S3Prefix","S3Uri":"s3://${aws_s3_bucket.ml_bucket.id}/data/","S3DataDistributionType":"FullyReplicated"}}}]' \
  --output-data-config S3OutputPath=s3://${aws_s3_bucket.ml_bucket.id}/models/ \
  --resource-config InstanceType=ml.m5.xlarge,InstanceCount=1,VolumeSizeInGB=30 \
  --hyper-parameters '{"sagemaker_program":"sagemaker_train.py","sagemaker_submit_directory":"s3://${aws_s3_bucket.ml_bucket.id}/code/sourcedir.tar.gz","n-estimators":"100","max-depth":"10"}' \
  --stopping-condition MaxRuntimeInSeconds=3600 \
  --region ${var.aws_region} \
  --profile edii-ai-bot-1

echo "Waiting for training job to complete..."
aws sagemaker wait training-job-completed-or-stopped --training-job-name $JOB_NAME --region ${var.aws_region} --profile edii-ai-bot-1

# Get the model artifact path
MODEL_ARTIFACT=$(aws sagemaker describe-training-job --training-job-name $JOB_NAME --region ${var.aws_region} --profile edii-ai-bot-1 --query 'ModelArtifacts.S3ModelArtifacts' --output text)
echo "Model artifact: $MODEL_ARTIFACT"
echo $MODEL_ARTIFACT > /tmp/model_artifact_path.txt
EOF
  }

  depends_on = [
    aws_s3_object.training_data,
    aws_s3_object.training_script,
    null_resource.wait_for_role
  ]
}

# Get model artifact path
data "local_file" "model_artifact" {
  filename = "/tmp/model_artifact_path.txt"
  depends_on = [null_resource.training_job]
}

# SageMaker Model  
resource "aws_sagemaker_model" "model" {
  name               = "${var.project_name}-model-${formatdate("YYYY-MM-DD-hhmm", timestamp())}"
  execution_role_arn = aws_iam_role.sagemaker_role.arn

  primary_container {
    image          = "683313688378.dkr.ecr.${var.aws_region}.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3"
    model_data_url = trimspace(data.local_file.model_artifact.content)
    environment = {
      SAGEMAKER_PROGRAM          = "train.py"
      SAGEMAKER_SUBMIT_DIRECTORY = "s3://${aws_s3_bucket.ml_bucket.id}/code/train.py"
    }
  }

  depends_on = [null_resource.training_job]
}

# Endpoint Configuration
resource "aws_sagemaker_endpoint_configuration" "endpoint_config" {
  name = "${var.project_name}-config-${formatdate("YYYY-MM-DD-hhmm", timestamp())}"

  production_variants {
    variant_name           = "AllTraffic"
    model_name            = aws_sagemaker_model.model.name
    initial_instance_count = 1
    instance_type         = "ml.t2.medium"
  }
}

# Endpoint
resource "aws_sagemaker_endpoint" "endpoint" {
  name                 = "${var.project_name}-endpoint"
  endpoint_config_name = aws_sagemaker_endpoint_configuration.endpoint_config.name
}

# Outputs
output "endpoint_name" {
  value = aws_sagemaker_endpoint.endpoint.name
  description = "SageMaker endpoint name"
}

output "bucket_name" {
  value = aws_s3_bucket.ml_bucket.id
  description = "S3 bucket name"
}


output "test_command" {
  value = "python test_endpoint.py --endpoint-name ${aws_sagemaker_endpoint.endpoint.name}"
  description = "Command to test the endpoint"
}