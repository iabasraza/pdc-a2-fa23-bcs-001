#!/usr/bin/env bash
# Run as root on Ubuntu 24.04. Contains no account credentials.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y ca-certificates curl git docker.io python3-venv fontconfig openjdk-21-jre-headless
install -d -m 0755 /etc/apt/keyrings
curl -fsSL https://pkg.jenkins.io/debian-stable/jenkins.io-2026.key \
    -o /etc/apt/keyrings/jenkins-keyring.asc
printf '%s\n' 'deb [signed-by=/etc/apt/keyrings/jenkins-keyring.asc] https://pkg.jenkins.io/debian-stable binary/' \
    > /etc/apt/sources.list.d/jenkins.list
apt-get update
apt-get install -y jenkins
python3 -m venv /opt/pdc-tools
/opt/pdc-tools/bin/pip install 'kaggle==2.2.5' 'six==1.17.0'
ln -sf /opt/pdc-tools/bin/kaggle /usr/local/bin/kaggle
usermod -aG docker jenkins
if id ubuntu >/dev/null 2>&1; then
    usermod -aG docker ubuntu
fi
systemctl enable --now docker
systemctl enable jenkins
systemctl restart jenkins
echo 'PDC bootstrap complete'
