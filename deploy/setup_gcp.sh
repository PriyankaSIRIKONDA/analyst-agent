#!/usr/bin/env bash
# One-time Google Cloud setup for the Cloud Run demo. Safe to run again.
#
#   gcloud auth login
#   ./deploy/setup_gcp.sh <project-id> [region]        (default region: europe-west1, Belgium)
#
# It creates: an image registry, a runtime identity that can only read the app's secrets, a
# deploy identity that GitHub Actions of this repository can use without a stored key, and the
# secrets themselves (you are asked for them, nothing is written to disk). At the end it prints
# the repository variables that .github/workflows/deploy.yml needs.
set -euo pipefail

PROJECT="${1:?usage: setup_gcp.sh <project-id> [region]}"
REGION="${2:-europe-west1}"
REPO="${GITHUB_REPO:-PriyankaSIRIKONDA/analyst-agent}"
SERVICE=analyst-agent
RUNTIME="$SERVICE-run@$PROJECT.iam.gserviceaccount.com"
DEPLOYER="$SERVICE-deploy@$PROJECT.iam.gserviceaccount.com"

gcloud config set project "$PROJECT" --quiet
NUMBER="$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')"

echo "== APIs"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com \
  secretmanager.googleapis.com iamcredentials.googleapis.com sts.googleapis.com

echo "== Image registry"
gcloud artifacts repositories describe "$SERVICE" --location "$REGION" >/dev/null 2>&1 ||
  gcloud artifacts repositories create "$SERVICE" --location "$REGION" \
    --repository-format docker --description "analyst-agent images"

echo "== Service accounts"
for name in run deploy; do
  gcloud iam service-accounts describe "$SERVICE-$name@$PROJECT.iam.gserviceaccount.com" \
    >/dev/null 2>&1 || gcloud iam service-accounts create "$SERVICE-$name"
done
gcloud artifacts repositories add-iam-policy-binding "$SERVICE" --location "$REGION" \
  --member "serviceAccount:$DEPLOYER" --role roles/artifactregistry.writer --quiet >/dev/null
gcloud projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$DEPLOYER" \
  --role roles/run.admin --condition None --quiet >/dev/null
gcloud iam service-accounts add-iam-policy-binding "$RUNTIME" \
  --member "serviceAccount:$DEPLOYER" --role roles/iam.serviceAccountUser --quiet >/dev/null

echo "== GitHub Actions sign-in (no stored key)"
gcloud iam workload-identity-pools describe github --location global >/dev/null 2>&1 ||
  gcloud iam workload-identity-pools create github --location global
gcloud iam workload-identity-pools providers describe "$SERVICE" --location global \
  --workload-identity-pool github >/dev/null 2>&1 ||
  gcloud iam workload-identity-pools providers create-oidc "$SERVICE" --location global \
    --workload-identity-pool github \
    --issuer-uri "https://token.actions.githubusercontent.com" \
    --attribute-mapping "google.subject=assertion.sub,attribute.repository=assertion.repository" \
    --attribute-condition "assertion.repository == '$REPO'"
gcloud iam service-accounts add-iam-policy-binding "$DEPLOYER" \
  --role roles/iam.workloadIdentityUser --quiet >/dev/null \
  --member "principalSet://iam.googleapis.com/projects/$NUMBER/locations/global/workloadIdentityPools/github/attribute.repository/$REPO"

echo "== Secrets (input is hidden; leave empty to keep the current value)"
secret() {
  local name="$1" prompt="$2" value
  gcloud secrets describe "$name" >/dev/null 2>&1 ||
    gcloud secrets create "$name" --replication-policy automatic
  read -r -s -p "$prompt: " value; echo
  if [ -n "$value" ]; then
    printf '%s' "$value" | gcloud secrets versions add "$name" --data-file=- >/dev/null
  fi
  gcloud secrets add-iam-policy-binding "$name" --member "serviceAccount:$RUNTIME" \
    --role roles/secretmanager.secretAccessor --quiet >/dev/null
}
secret "$SERVICE-gemini-key" "Gemini API key"
secret "$SERVICE-api-keys" "API_KEYS entry (name:hash from 'python -m analyst_agent.security new-key <name>')"

cat <<END

Done. Add these repository variables on GitHub (Settings > Secrets and variables > Actions >
Variables), then run the Deploy workflow:

  GCP_PROJECT   $PROJECT
  GCP_REGION    $REGION
  GCP_PROVIDER  projects/$NUMBER/locations/global/workloadIdentityPools/github/providers/$SERVICE

Set a budget alert as well: https://console.cloud.google.com/billing/budgets?project=$PROJECT
END
