#!/usr/bin/env bash
# Delete everything bootstrap_aws.sh created, so the account stops spending credits.
set -uo pipefail
AWS_REGION="${AWS_REGION:-ap-south-1}"
APP=fraud-api
export AWS_REGION AWS_PAGER=""

IDS=$(aws ec2 describe-instances --filters "Name=tag:Name,Values=$APP" "Name=instance-state-name,Values=pending,running,stopped" \
  --query 'Reservations[].Instances[].InstanceId' --output text)
if [ -n "$IDS" ]; then
  aws ec2 terminate-instances --instance-ids $IDS >/dev/null
  aws ec2 wait instance-terminated --instance-ids $IDS
fi
SG_ID=$(aws ec2 describe-security-groups --filters Name=group-name,Values="$APP-sg" --query 'SecurityGroups[0].GroupId' --output text)
[ "$SG_ID" != "None" ] && aws ec2 delete-security-group --group-id "$SG_ID"

aws ecr delete-repository --repository-name "$APP" --force >/dev/null
aws ssm delete-parameter --name "/$APP/admin-token"
aws logs delete-log-group --log-group-name "/$APP" 2>/dev/null

aws iam remove-role-from-instance-profile --instance-profile-name "$APP-ec2" --role-name "$APP-ec2"
aws iam delete-instance-profile --instance-profile-name "$APP-ec2"
for p in AmazonSSMManagedInstanceCore AmazonEC2ContainerRegistryReadOnly CloudWatchAgentServerPolicy; do
  aws iam detach-role-policy --role-name "$APP-ec2" --policy-arn "arn:aws:iam::aws:policy/$p"
done
aws iam delete-role-policy --role-name "$APP-ec2" --policy-name read-admin-token
aws iam delete-role --role-name "$APP-ec2"
aws iam delete-role-policy --role-name "$APP-github" --policy-name deploy
aws iam delete-role --role-name "$APP-github"
echo "torn down (the GitHub OIDC provider is left in place; it is free and may be shared)"
