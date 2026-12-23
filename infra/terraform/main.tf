# One GPU VM (single- or multi-GPU instance type) with Docker + NVIDIA container runtime,
# this repository cloned, and the model cache on a separate volume.
#
#   cd infra/terraform
#   terraform init
#   terraform apply -var 'allowed_ssh_cidr=<your.public.ip>/32' -var 'key_name=<keypair>'
#
# Cost: GPU instances are billed by the hour. `terraform destroy` when done.

terraform {
  required_version = ">= 1.5"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.region
}

# NVIDIA-driver base AMI published by AWS. The name pattern is AWS's; verify it still
# matches in your region (`aws ec2 describe-images --owners amazon --filters ...`).
data "aws_ami" "gpu_base" {
  most_recent = true
  owners      = ["amazon"]
  filter {
    name   = "name"
    values = [var.ami_name_pattern]
  }
  filter {
    name   = "architecture"
    values = ["x86_64"]
  }
}

resource "aws_security_group" "perflab" {
  name_prefix = "perflab-"
  description = "SSH only, from one CIDR. The inference API is reached through an SSH tunnel."

  ingress {
    description = "SSH"
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = [var.allowed_ssh_cidr]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_instance" "gpu" {
  ami                    = data.aws_ami.gpu_base.id
  instance_type          = var.instance_type
  key_name               = var.key_name
  vpc_security_group_ids = [aws_security_group.perflab.id]

  root_block_device {
    volume_size = 100
    volume_type = "gp3"
  }

  metadata_options {
    http_tokens = "required" # IMDSv2 only
  }

  user_data = templatefile("${path.module}/cloud-init.yaml", {
    repo_url = var.repo_url
    repo_ref = var.repo_ref
  })

  tags = {
    Name    = "perflab-${var.instance_type}"
    Project = "open-llm-inference-perf-lab"
  }
}

resource "aws_ebs_volume" "models" {
  availability_zone = aws_instance.gpu.availability_zone
  size              = var.model_volume_gb
  type              = "gp3"
  throughput        = 500
  tags              = { Name = "perflab-models" }
}

resource "aws_volume_attachment" "models" {
  device_name = "/dev/sdf"
  volume_id   = aws_ebs_volume.models.id
  instance_id = aws_instance.gpu.id
}
