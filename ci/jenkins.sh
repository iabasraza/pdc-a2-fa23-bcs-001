#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

batch=""
baseline_output=""
if [[ "${1:-}" == "--baseline-output" ]]; then
    baseline_output="${2:?Provide the directory containing model.pt and metrics.json}"
    test -s "$baseline_output/model.pt"
    test -s "$baseline_output/metrics.json"
elif [[ "${1:-}" != "--baseline" ]]; then
    changed=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/)
    while IFS= read -r path; do
        [[ "$path" =~ ^data/(batch_[a-zA-Z0-9_-]+)\.csv$ ]] || continue
        [[ -z "$batch" ]] || { echo "Expected one batch per push"; exit 1; }
        batch="${BASH_REMATCH[1]}"
        batch_path="$path"
    done <<< "$changed"
    [[ -n "$batch" ]] || { echo "No batch changed"; exit 0; }
fi

: "${KAGGLE_CHECKPOINT_DATASET:?}"
if [[ -z "$baseline_output" ]]; then
    : "${KAGGLE_KERNEL:?}"
fi
if [[ -n "$batch" ]]; then
    : "${KAGGLE_BATCH_DATASET:?}"
fi
: "${DOCKERHUB_USER:?}" "${DOCKERHUB_TOKEN:?}" "${APP_URL:?}"
version="build-${BUILD_NUMBER:-0}"
if [[ -n "$baseline_output" ]]; then
    version="build-0"
fi
image="$DOCKERHUB_USER/fa23-bcs-001-food101"
port="${APP_PORT:-8000}"
container="food101"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export DOCKER_CONFIG="$work/docker"
mkdir -p "$DOCKER_CONFIG" "$work/output" "$work/batch" "$work/checkpoint"

wait_for() {
    local seconds=$1 status
    shift
    local deadline=$((SECONDS + seconds))
    while (( SECONDS < deadline )); do
        status=$(timeout 45 "$@" 2>&1) || { echo "$status"; return 1; }
        echo "$status"
        case "$(printf '%s' "$status" | tr '[:upper:]' '[:lower:]')" in
            *error*|*failed*|*cancel*) return 1 ;;
            *complete*|*ready*) return 0 ;;
        esac
        sleep 15
    done
    echo "Timed out waiting for $*"
    return 1
}

dataset_metadata() {
    python3 - "$1" "$2" <<'PY'
import json
from pathlib import Path
import sys

directory, dataset_id = sys.argv[1:]
(Path(directory) / "dataset-metadata.json").write_text(json.dumps({
    "id": dataset_id, "title": dataset_id.split("/", 1)[1],
    "licenses": [{"name": "other"}],
}))
PY
}

stage_args=(--kernel "${KAGGLE_KERNEL:-}" --version "$version")
limit=7200
if [[ -n "$batch" ]]; then
    cp "$batch_path" "$work/batch/"
    dataset_metadata "$work/batch" "$KAGGLE_BATCH_DATASET"
    kaggle datasets version -p "$work/batch" -m "$version $batch"
    wait_for 600 kaggle datasets status "$KAGGLE_BATCH_DATASET"
    stage_args+=(--batch "$batch" --batch-dataset "$KAGGLE_BATCH_DATASET"
                 --checkpoint-dataset "$KAGGLE_CHECKPOINT_DATASET")
    limit=2400
fi
if [[ -n "$baseline_output" ]]; then
    cp "$baseline_output/"{model.pt,metrics.json} "$work/output/"
    if [[ -s "$baseline_output/speedup.json" ]]; then
        cp "$baseline_output/speedup.json" "$work/output/"
    fi
else
    python3 ci/stage_kaggle.py "$work/kaggle" "${stage_args[@]}"
    kaggle kernels push -p "$work/kaggle" --accelerator NvidiaTeslaT4 --timeout "$limit"
    wait_for "$limit" kaggle kernels status "$KAGGLE_KERNEL"
    kaggle kernels output "$KAGGLE_KERNEL" -p "$work/output" --force
fi
if [[ -s "$work/output/speedup.json" ]]; then
    mkdir -p artifacts
    cp "$work/output/speedup.json" artifacts/
fi

if ! curl --fail --silent --show-error --max-time 15 "$APP_URL/accuracy" > "$work/current.json"; then
    printf '{"accuracy":0}\n' > "$work/current.json"
fi
decision=$(python3 - "$work/output/metrics.json" "$work/current.json" "$version" "${batch:-none}" <<'PY'
import json
from pathlib import Path
import sys

candidate, current = [json.loads(Path(path).read_text()) for path in sys.argv[1:3]]
if (candidate["model_version"], candidate["trained_on_batch"], candidate["student_id"]) != (
    sys.argv[3], sys.argv[4], "FA23-BCS-001"
):
    raise ValueError("Kaggle output does not match the requested build")
if not all(0 <= row["accuracy"] <= 1 for row in (candidate, current)):
    raise ValueError("Invalid accuracy")
print("deploy" if candidate["accuracy"] > current["accuracy"] else "reject")
PY
)
if [[ "$decision" == "reject" ]]; then
    echo "model rejected"
    exit 0
fi

mkdir -p artifacts
cp "$work/output/"{model.pt,metrics.json} artifacts/
printf '%s' "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
docker build -t "$image:$version" .
smoke=$(docker run -d -p 127.0.0.1::8000 "$image:$version")
trap 'docker rm -f "$smoke" >/dev/null 2>&1 || true; rm -rf "$work"' EXIT
smoke_port=$(docker port "$smoke" 8000/tcp)
curl --fail --silent --show-error --retry 10 --retry-connrefused --retry-delay 2 \
    "http://$smoke_port/accuracy" > "$work/smoke.json"
verify_metrics() {
    python3 - "$1" artifacts/metrics.json <<'PYTHON'
import json
from pathlib import Path
import sys

if json.loads(Path(sys.argv[1]).read_text()) != json.loads(Path(sys.argv[2]).read_text()):
    raise ValueError("Container returned unexpected metrics")
PYTHON
}
verify_metrics "$work/smoke.json"

docker tag "$image:$version" "$image:latest"
docker push "$image:$version"
docker push "$image:latest"
cp artifacts/model.pt "$work/checkpoint/"
dataset_metadata "$work/checkpoint" "$KAGGLE_CHECKPOINT_DATASET"
if [[ -n "$batch" ]] || kaggle datasets status "$KAGGLE_CHECKPOINT_DATASET" >/dev/null 2>&1; then
    kaggle datasets version -p "$work/checkpoint" -m "$version"
else
    kaggle datasets create -p "$work/checkpoint"
fi
wait_for 600 kaggle datasets status "$KAGGLE_CHECKPOINT_DATASET"

if docker container inspect "$container" >/dev/null 2>&1; then
    docker rm -f "$container"
fi
docker run -d --name "$container" --restart always -p "$port:8000" "$image:$version"
curl --fail --silent --show-error --retry 10 --retry-connrefused --retry-delay 2 "$APP_URL/accuracy" > "$work/deployed.json"
verify_metrics "$work/deployed.json"
cat "$work/deployed.json"
echo "model deployed"
