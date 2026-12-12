#!/bin/sh
# Runs when the Nginx container starts (official image runs /docker-entrypoint.d/*.sh).
# Copies the API key from the Docker secret into a header Nginx adds when it
# forwards requests to the gateway, so browsers never need to know the key.
set -e
KEY=$(tr -d '\r\n' < /run/secrets/api_key)
printf 'proxy_set_header X-API-Key "%s";\n' "$KEY" > /etc/nginx/api_key.inc
