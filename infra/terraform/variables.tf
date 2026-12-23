variable "region" {
  type    = string
  default = "us-east-1"
}

variable "instance_type" {
  description = "Single GPU (e.g. g6e.xlarge) for TP=1 work; multi-GPU (e.g. g6e.12xlarge, p5.48xlarge) for TP sweeps."
  type        = string
  default     = "g6e.xlarge"
}

variable "ami_name_pattern" {
  type    = string
  default = "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)*"
}

variable "key_name" {
  description = "Existing EC2 key pair name."
  type        = string
}

variable "allowed_ssh_cidr" {
  description = "The one CIDR allowed to SSH in. No default on purpose: never 0.0.0.0/0."
  type        = string
  validation {
    condition     = var.allowed_ssh_cidr != "0.0.0.0/0"
    error_message = "Refusing to open SSH to the whole internet."
  }
}

variable "repo_url" {
  type    = string
  default = "https://github.com/<owner>/open-llm-inference-perf-lab.git"
}

variable "repo_ref" {
  description = "Commit or tag to check out. Pin it: results record this commit."
  type        = string
  default     = "main"
}

variable "model_volume_gb" {
  type    = number
  default = 500
}
