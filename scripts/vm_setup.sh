#!/bin/bash
# Run once on a fresh Ubuntu 24.04 VM:  sudo bash scripts/vm_setup.sh
set -euxo pipefail

if ! swapon --show | grep -q swapfile; then
  fallocate -l 4G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

apt-get update
apt-get install -y git curl docker.io fontconfig openjdk-21-jre python3-venv

mkdir -p /etc/apt/keyrings
wget -O /etc/apt/keyrings/jenkins-keyring.asc https://pkg.jenkins.io/debian-stable/jenkins.io-2026.key
echo "deb [signed-by=/etc/apt/keyrings/jenkins-keyring.asc] https://pkg.jenkins.io/debian-stable binary/" \
  > /etc/apt/sources.list.d/jenkins.list
apt-get update
apt-get install -y jenkins

python3 -m venv /opt/kaggle
/opt/kaggle/bin/pip install --upgrade pip kaggle
ln -sf /opt/kaggle/bin/kaggle /usr/local/bin/kaggle

usermod -aG docker jenkins
usermod -aG docker ubuntu || true
systemctl enable docker jenkins
systemctl restart jenkins

kaggle --version
echo "Jenkins first password:"
cat /var/lib/jenkins/secrets/initialAdminPassword
