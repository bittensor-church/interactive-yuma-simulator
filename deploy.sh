#!/bin/sh
# Copyright 2024, Reef Technologies (reef.pl), All rights reserved.
set -eux

if [ ! -f ".env" ]; then
    echo "\e[31mPlease setup the environment first!\e[0m";
    exit 1;
fi

# --pull refreshes base images, so rebuilt images pick up fixed CA bundles
docker compose build --pull --build-arg DEPLOY_SHA=$DEPLOY_SHA
# refresh images that are not built locally (db, redis, nginx)
docker compose pull --ignore-buildable

# Tag the first image from multi-stage app Dockerfile to mark it as not dangling
#BASE_IMAGE=$(docker images --quiet --filter="label=builder=true" | head -n1)
#docker image tag "${BASE_IMAGE}" project/app-builder

# collect static files to external storage while old app is still running
# docker compose run --rm app sh -c "python manage.py collectstatic --no-input"

# gather the services to stop: everything defined in docker-compose.yml except db and redis.
# Read them from the compose file, not from `docker compose ps`: `ps` also lists containers of
# services that were removed from the file, and `docker compose stop` fails on those
# (they are dropped by `up -d --remove-orphans` below).
SERVICES=$(
  docker compose config --services 2>/dev/null \
    | grep -v -x -e db -e redis \
    || true
)

# only stop if SERVICES isn’t empty
if [ -n "$SERVICES" ]; then
  # shellcheck disable=2086
  docker compose stop $SERVICES
else
  echo "No services to stop."
fi

docker compose up -d db  # in case it hasn't been launched before
# backup db before any database changes
#docker compose run --rm backups ./backup-db.sh
# start the app container only in order to perform migrations
docker compose run --rm app sh -c "python manage.py wait_for_database --timeout 10; python manage.py migrate"

# start everything; drop containers of services removed from docker-compose.yml
docker compose up -d --remove-orphans

# Clean all dangling images
docker images --quiet --filter=dangling=true \
    | xargs --no-run-if-empty docker rmi \
    || true

# Drop build cache that no build has used for a week; otherwise every dependency rebuild
# leaves its layers behind until the disk fills up
docker builder prune -f --filter "until=168h" || true

# Install the rt-security collector on the host, once. From then on it runs every day by itself, outside this
# Compose project, and updates itself. Without LOKI_USER and LOKI_PASSWORD in .env there is nothing to
# install. Neither that nor a failure fails the deploy.
./bin/rt-security-collector.sh install --login-file .env || true
