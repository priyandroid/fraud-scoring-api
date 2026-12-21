# Runs ON the EC2 instance via SSM Run Command (sent by the GitHub workflow).
# Expects IMAGE and AWS_REGION in the environment. Swaps the container and
# rolls back to the previous image if the new one fails its health check.
set -euo pipefail
APP=fraud-api
REGISTRY="${IMAGE%%/*}"

aws ecr get-login-password --region "$AWS_REGION" | docker login --username AWS --password-stdin "$REGISTRY"
docker pull "$IMAGE"

PREV=$(docker inspect --format '{{.Config.Image}}' "$APP" 2>/dev/null || true)
ADMIN_TOKEN=$(aws ssm get-parameter --region "$AWS_REGION" --name "/$APP/admin-token" --with-decryption \
  --query Parameter.Value --output text 2>/dev/null || echo "")

run() {
  docker run -d --name "$APP" --restart unless-stopped -p 80:8080 \
    -e ADMIN_TOKEN="$ADMIN_TOKEN" \
    --log-driver awslogs --log-opt awslogs-region="$AWS_REGION" \
    --log-opt awslogs-group="/$APP" --log-opt awslogs-create-group=true \
    "$1"
}

docker rm -f "$APP" >/dev/null 2>&1 || true
run "$IMAGE"

for _ in $(seq 1 30); do
  if curl -fsS localhost/health; then
    echo; echo "deployed $IMAGE"
    docker image prune -af --filter "until=72h" >/dev/null || true
    exit 0
  fi
  sleep 2
done

echo "health check failed for $IMAGE"
docker logs --tail 50 "$APP" || true
docker rm -f "$APP" || true
if [ -n "$PREV" ]; then
  echo "rolling back to $PREV"
  run "$PREV"
fi
exit 1
