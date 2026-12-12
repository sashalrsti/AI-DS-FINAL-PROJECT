#!/bin/bash
# Run ONCE on every EC2 node (Ubuntu): installs Docker and enables time sync.
#   curl -fsSL <raw URL of this file> | bash      or copy it over and run: bash setup_node.sh
set -e
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"
# Clock synchronisation (NTP). On EC2, chrony uses the Amazon Time Sync Service.
sudo apt-get install -y chrony
sudo systemctl enable --now chrony
chronyc tracking | head -5
echo "Done. Log out and back in so you can run docker without sudo."
