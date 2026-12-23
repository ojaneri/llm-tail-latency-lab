output "instance_id" {
  value = aws_instance.gpu.id
}

output "public_dns" {
  value = aws_instance.gpu.public_dns
}

output "ssh_tunnel" {
  description = "Reach the inference API locally without exposing it."
  value       = "ssh -L 8000:localhost:8000 ubuntu@${aws_instance.gpu.public_dns}"
}
