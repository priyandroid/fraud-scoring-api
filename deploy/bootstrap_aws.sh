#!/usr/bin/env bash
# One-time AWS setup for the fraud scoring API. Run from your laptop with an
# admin-ish AWS CLI profile:
#
#   GITHUB_REPO=<your-gh-user>/fraud-scoring-api ./deploy/bootstrap_aws.sh
#
# Creates (all tagged project=fraud-api):
#   * ECR repository             fraud-api
#   * EC2 instance               t3.small, Amazon Linux 2023, Docker, port 80 open
#   * EC2 instance role          SSM (no SSH needed), ECR pull, CloudWatch Logs
#   * SSM parameter              /fraud-api/admin-token (protects /monitoring/*)
#   * GitHub OIDC role           lets Actions push images and deploy, no stored keys
#
# Prints the values to paste into GitHub (Settings > Secrets and variables > Actions).
# Tear everything down with ./deploy/teardown_aws.sh.
set -euo pipefail

: "${GITHUB_REPO:?set GITHUB_REPO=owner/repo}"
AWS_REGION="${AWS_REGION:-ap-south-1}"
INSTANCE_TYPE="${INSTANCE_TYPE:-t3.small}"   # t3.micro also works (1 GB RAM, tighter)
APP=fraud-api
export AWS_REGION AWS_PAGER=""

ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
TAGS="Key=project,Value=$APP"
echo "Account $ACCOUNT_ID, region $AWS_REGION, repo $GITHUB_REPO"

# --- ECR ----------------------------------------------------------------------
aws ecr describe-repositories --repository-names "$APP" >/dev/null 2>&1 || \
  aws ecr create-repository --repository-name "$APP" --image-scanning-configuration scanOnPush=true \
    --tags "$TAGS" >/dev/null
aws ecr put-lifecycle-policy --repository-name "$APP" --lifecycle-policy-text \
  '{"rules":[{"rulePriority":1,"description":"keep last 10","selection":{"tagStatus":"any","countType":"imageCountMoreThan","countNumber":10},"action":{"type":"expire"}}]}' >/dev/null
echo "ECR: $ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$APP"

# --- admin token for /monitoring endpoints -------------------------------------
if ! aws ssm get-parameter --name "/$APP/admin-token" >/dev/null 2>&1; then
  aws ssm put-parameter --name "/$APP/admin-token" --type SecureString \
    --value "$(openssl rand -hex 24)" --tags "$TAGS" >/dev/null
fi

# --- EC2 instance role ---------------------------------------------------------
if ! aws iam get-role --role-name "$APP-ec2" >/dev/null 2>&1; then
  aws iam create-role --role-name "$APP-ec2" --tags "$TAGS" --assume-role-policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null
  for p in AmazonSSMManagedInstanceCore AmazonEC2ContainerRegistryReadOnly CloudWatchAgentServerPolicy; do
    aws iam attach-role-policy --role-name "$APP-ec2" --policy-arn "arn:aws:iam::aws:policy/$p"
  done
  aws iam put-role-policy --role-name "$APP-ec2" --policy-name read-admin-token --policy-document \
    "{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Action\":\"ssm:GetParameter\",\"Resource\":\"arn:aws:ssm:$AWS_REGION:$ACCOUNT_ID:parameter/$APP/*\"}]}"
  aws iam create-instance-profile --instance-profile-name "$APP-ec2" >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name "$APP-ec2" --role-name "$APP-ec2"
  echo "waiting for instance profile to propagate..."; sleep 15
fi

# --- security group: HTTP in, nothing else (no SSH; use SSM Session Manager) ---
VPC_ID=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
SG_ID=$(aws ec2 describe-security-groups --filters Name=group-name,Values="$APP-sg" Name=vpc-id,Values="$VPC_ID" \
  --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null || echo None)
if [ "$SG_ID" = "None" ]; then
  SG_ID=$(aws ec2 create-security-group --group-name "$APP-sg" --description "fraud api http" --vpc-id "$VPC_ID" \
    --tag-specifications "ResourceType=security-group,Tags=[{$TAGS}]" --query GroupId --output text)
  aws ec2 authorize-security-group-ingress --group-id "$SG_ID" --protocol tcp --port 80 --cidr 0.0.0.0/0 >/dev/null
fi

# --- EC2 instance --------------------------------------------------------------
INSTANCE_ID=$(aws ec2 describe-instances --filters "Name=tag:Name,Values=$APP" "Name=instance-state-name,Values=pending,running,stopped" \
  --query 'Reservations[0].Instances[0].InstanceId' --output text)
if [ "$INSTANCE_ID" = "None" ]; then
  AMI_ID=$(aws ssm get-parameter --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
    --query Parameter.Value --output text)
  USER_DATA=$(cat <<'EOF'
#!/bin/bash
dnf install -y docker
systemctl enable --now docker
EOF
)
  INSTANCE_ID=$(aws ec2 run-instances --image-id "$AMI_ID" --instance-type "$INSTANCE_TYPE" \
    --iam-instance-profile Name="$APP-ec2" --security-group-ids "$SG_ID" \
    --metadata-options HttpTokens=required,HttpPutResponseHopLimit=2 \
    --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=20,VolumeType=gp3}' \
    --user-data "$USER_DATA" \
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$APP},{$TAGS}]" \
    --query 'Instances[0].InstanceId' --output text)
  echo "launched $INSTANCE_ID, waiting for it to run..."
  aws ec2 wait instance-running --instance-ids "$INSTANCE_ID"
fi
PUBLIC_IP=$(aws ec2 describe-instances --instance-ids "$INSTANCE_ID" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)

# --- GitHub Actions OIDC role ----------------------------------------------------
OIDC_ARN="arn:aws:iam::$ACCOUNT_ID:oidc-provider/token.actions.githubusercontent.com"
aws iam get-open-id-connect-provider --open-id-connect-provider-arn "$OIDC_ARN" >/dev/null 2>&1 || \
  aws iam create-open-id-connect-provider --url https://token.actions.githubusercontent.com \
    --client-id-list sts.amazonaws.com >/dev/null

if ! aws iam get-role --role-name "$APP-github" >/dev/null 2>&1; then
  aws iam create-role --role-name "$APP-github" --tags "$TAGS" --assume-role-policy-document "$(cat <<EOF
{"Version":"2012-10-17","Statement":[{"Effect":"Allow",
 "Principal":{"Federated":"$OIDC_ARN"},
 "Action":"sts:AssumeRoleWithWebIdentity",
 "Condition":{"StringEquals":{"token.actions.githubusercontent.com:aud":"sts.amazonaws.com",
                              "token.actions.githubusercontent.com:sub":"repo:$GITHUB_REPO:ref:refs/heads/main"}}}]}
EOF
)" >/dev/null
fi
aws iam put-role-policy --role-name "$APP-github" --policy-name deploy --policy-document "$(cat <<EOF
{"Version":"2012-10-17","Statement":[
 {"Effect":"Allow","Action":"ecr:GetAuthorizationToken","Resource":"*"},
 {"Effect":"Allow","Action":["ecr:BatchCheckLayerAvailability","ecr:InitiateLayerUpload","ecr:UploadLayerPart",
   "ecr:CompleteLayerUpload","ecr:PutImage","ecr:BatchGetImage","ecr:GetDownloadUrlForLayer"],
  "Resource":"arn:aws:ecr:$AWS_REGION:$ACCOUNT_ID:repository/$APP"},
 {"Effect":"Allow","Action":"ssm:SendCommand","Resource":[
   "arn:aws:ec2:$AWS_REGION:$ACCOUNT_ID:instance/$INSTANCE_ID",
   "arn:aws:ssm:$AWS_REGION::document/AWS-RunShellScript"]},
 {"Effect":"Allow","Action":["ssm:GetCommandInvocation","ssm:ListCommandInvocations"],"Resource":"*"}
]}
EOF
)"

cat <<EOF

Done. Add these to GitHub > Settings > Secrets and variables > Actions:

  Variables:
    AWS_REGION       = $AWS_REGION
    AWS_ROLE_ARN     = arn:aws:iam::$ACCOUNT_ID:role/$APP-github
    ECR_REPOSITORY   = $APP
    EC2_INSTANCE_ID  = $INSTANCE_ID
    API_URL          = http://$PUBLIC_IP

Admin token for /monitoring/* (keep it out of git):
    aws ssm get-parameter --name /$APP/admin-token --with-decryption --query Parameter.Value --output text

Push to main and the workflow builds, pushes to ECR and deploys to the instance.
EOF
