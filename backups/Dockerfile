FROM postgres:17
WORKDIR /root
COPY --from=ghcr.io/astral-sh/uv:0.13.14 /uv /uvx /bin/
COPY --from=getsentry/sentry-cli:3.8.2 /bin/sentry-cli /bin/
# Python comes from uv below: the base image distro no longer ships python3.11.
# uv installs the newest 3.11 release it knows, so upgrading uv upgrades Python.
RUN apt-get update && apt-get install -y cron zstd
# The postgres entrypoint runs gosu only to start the server, which this image never does.
# gosu is built with Go 1.24.6, whose standard library scanners report as vulnerable.
RUN rm /usr/local/bin/gosu
COPY --chmod=0755 docker-entrypoint.sh /
COPY --chmod=0644 cron.d/backup /etc/cron.d/backup
COPY bin ./
RUN uv venv --python 3.11 .venv && uv pip install -r requirements.txt

ARG DEPLOY_SHA
LABEL org.opencontainers.image.source="https://github.com/bittensor-church/interactive-yuma-simulator" \
      org.opencontainers.image.revision="$DEPLOY_SHA"

CMD ["/docker-entrypoint.sh"]
