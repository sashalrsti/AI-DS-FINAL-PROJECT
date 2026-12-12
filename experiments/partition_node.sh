#!/bin/bash
# E5b - node failure. Run on NODE C while the load test runs.
#   sudo ./partition_node.sh on     node C disappears from the network (SSH kept open)
#   sudo ./partition_node.sh off    node C comes back
# Cutting the network simulates a sudden node crash better than a clean shutdown:
# nobody is told, so RabbitMQ and Swarm must DETECT the failure (missed heartbeats).
set -e
if [ "$1" = "on" ]; then
  iptables -I INPUT 1 -p tcp --dport 22 -j ACCEPT
  iptables -I OUTPUT 1 -p tcp --sport 22 -j ACCEPT
  iptables -A INPUT -j DROP
  iptables -A OUTPUT -j DROP
  echo "$(date -u +%H:%M:%S) UTC - node partitioned"
elif [ "$1" = "off" ]; then
  iptables -D INPUT -j DROP; iptables -D OUTPUT -j DROP
  iptables -D INPUT -p tcp --dport 22 -j ACCEPT; iptables -D OUTPUT -p tcp --sport 22 -j ACCEPT
  echo "$(date -u +%H:%M:%S) UTC - node reconnected"
else
  echo "usage: sudo ./partition_node.sh on|off"; exit 1
fi
