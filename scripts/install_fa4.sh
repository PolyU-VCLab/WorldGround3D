#!/usr/bin/env bash
# Run inside the NGC 25.11 training container. Keep Torch, FLA and FA2 intact.
set -euo pipefail
target="${1:?Usage: bash scripts/install_fa4.sh /shared/path/fa4-4.0.0b36-cu13}"
[[ ! -e "$target" ]] || { echo "Runtime already exists: $target" >&2; exit 1; }
mkdir -p "$(dirname "$target")"
staging="${target}.install-$$"
trap 'rm -rf -- "$staging" "$staging.requirements.txt"' EXIT
cat > "$staging.requirements.txt" <<'EOF'
flash-attn-4==4.0.0b36
nvidia-cutlass-dsl==4.8.1
nvidia-cutlass-dsl-libs-base==4.8.1
nvidia-cutlass-dsl-libs-core==4.8.1
nvidia-cutlass-dsl-libs-cu12==4.8.1
nvidia-cutlass-dsl-libs-cu13==4.8.1
apache-tvm-ffi==0.1.15.post0
torch-c-dlpack-ext==0.1.5
quack-kernels==0.6.5
cuda-bindings==13.0.3
cuda-pathfinder==1.8.4
EOF
python -m pip install --no-deps --target "$staging" -r "$staging.requirements.txt"
mv "$staging.requirements.txt" "$staging/requirements.txt"
mv "$staging" "$target"
