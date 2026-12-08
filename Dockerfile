# Static hosting for the POC on Railway: Caddy serves POC/ on $PORT. No build step, no runtime dependencies.
FROM caddy:2-alpine
COPY deploy/Caddyfile /etc/caddy/Caddyfile
COPY POC /srv
