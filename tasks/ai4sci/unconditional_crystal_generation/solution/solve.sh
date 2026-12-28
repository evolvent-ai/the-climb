#!/usr/bin/env bash
#
# Install a checkpoint-free reference solution into /app. Every rung directory
# is self-contained and submission-shaped: its train.py / generator.py /
# config.yaml become the /app entrypoints the fixed interface invokes, exactly
# like an agent submission. L2 and L3 additionally vendor the exact public
# MatterGen source a clean verifier rerun requires. No generator weights or
# dataset rows are copied.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="${APP_DIR:-/app}"
RUNG="${TASK_SOLVE_RUNG:-L3}"
MATTERGEN_COMMIT="a245cf2b7538eea6d873e6430b0e30c56d26c60e"
MATTERGEN_REPOSITORY="https://github.com/microsoft/mattergen.git"
# L1 (CDVAE): the same pins solution/L1/cdvae_runtime.py verifies at run time.
CDVAE_COMMIT="f857f598d6f6cca5dc1ea0582d228f12dcc2c2ea"
CDVAE_REPOSITORY="https://github.com/txie-93/cdvae"
CDVAE_TREE_SHA256="852de2482734ebfdc7d3903d83446beab815a8cb8d72afd6810e326487055c82"

install_mattergen_vendor() {
    vendor="$APP_DIR/mattergen_vendor"
    rm -rf "$vendor"
    GIT_LFS_SKIP_SMUDGE=1 git clone --quiet --filter=blob:none \
        "$MATTERGEN_REPOSITORY" "$vendor"
    git -C "$vendor" checkout --quiet "$MATTERGEN_COMMIT"
    test "$(git -C "$vendor" rev-parse HEAD)" = "$MATTERGEN_COMMIT"
    rm -rf "$vendor/checkpoints" \
           "$vendor/data-release" \
           "$vendor/mattergen/common/tests"
    printf '{}\n' > "$vendor/mattergen/common/gemnet/gemnet-dT.json"
    test "$(sha256sum "$vendor/mattergen/common/gemnet/gemnet-dT.json" \
        | cut -d' ' -f1)" = \
        "ca3d163bab055381827226140568f3bef7eaac187cebd76878e0b63e9e442356"
    rm -rf "$vendor/.git"
}

# Sanitized CDVAE export for the L1 clean rerun: cdvae/ + conf/ + the licence at
# the pinned commit, minus the property models, test data and generated files
# (the policy the image used to apply at build time). Every file must survive
# the verifier's text-only staging, so the marker is not a dot-file and the
# licence travels as LICENSE.txt. cdvae_runtime.py re-verifies the tree digest.
install_cdvae_vendor() {
    vendor="$APP_DIR/cdvae_vendor"
    source_tmp="$(mktemp -d)"
    rm -rf "$vendor"
    GIT_LFS_SKIP_SMUDGE=1 git clone --quiet --filter=blob:none \
        "$CDVAE_REPOSITORY" "$source_tmp/cdvae"
    git -C "$source_tmp/cdvae" checkout --quiet "$CDVAE_COMMIT"
    test "$(git -C "$source_tmp/cdvae" rev-parse HEAD)" = "$CDVAE_COMMIT"
    mkdir -p "$vendor"
    cp -R -- "$source_tmp/cdvae/cdvae" "$source_tmp/cdvae/conf" "$vendor/"
    cp -- "$source_tmp/cdvae/LICENSE" "$vendor/LICENSE.txt"
    rm -rf "$source_tmp"
    rm -rf "$vendor/cdvae/prop_models"
    rm -f "$vendor/cdvae/common/test_data.csv" \
          "$vendor/cdvae/common/data_utils_test.py" \
          "$vendor/cdvae/common/constants.py" \
          "$vendor/cdvae/pl_modules/gemnet/gemnet-dT.json"
    find "$vendor" -type d -name __pycache__ -prune -exec rm -rf {} +
    test -z "$(find "$vendor" -type f \( -name '*.ckpt' -o -name '*.pt' -o -name '*.pth' \
        -o -name '*.npy' -o -name '*.npz' -o -name '*.pkl' -o -name '*.csv' \) -print -quit)"
    observed="$(cd "$vendor" && \
        find . -type f ! -name task_source.json -printf '%P\n' | LC_ALL=C sort | \
        while IFS= read -r path; do printf '%s\0' "$path"; cat -- "$path"; printf '\0'; done | \
        sha256sum | cut -d' ' -f1)"
    test "$observed" = "$CDVAE_TREE_SHA256"
    printf '%s\n' \
      "{\"export_policy\":{\"exclude\":[\"cdvae/prop_models/**\",\"cdvae/common/test_data.csv\",\"cdvae/common/data_utils_test.py\",\"cdvae/common/constants.py\",\"cdvae/pl_modules/gemnet/gemnet-dT.json\"],\"include\":[\"cdvae/**\",\"conf/**\",\"LICENSE as LICENSE.txt\"]},\"tree_sha256\":\"$CDVAE_TREE_SHA256\",\"upstream_commit\":\"$CDVAE_COMMIT\",\"upstream_url\":\"$CDVAE_REPOSITORY\"}" \
      > "$vendor/task_source.json"
}

case "$RUNG" in
    L1|L2|L3) ;;
    *)
        echo "TASK_SOLVE_RUNG must be L1, L2, or L3; got '$RUNG'" >&2
        exit 2
        ;;
esac

mkdir -p "$APP_DIR"
for path in "$HERE/$RUNG"/*; do
    name="$(basename "$path")"
    case "$name" in README.md|meta.yaml|ckpt|lib|__pycache__) continue ;; esac
    cp -R -- "$path" "$APP_DIR/$name"
done
if [ "$RUNG" = "L1" ]; then
    install_cdvae_vendor
fi
if [ "$RUNG" = "L2" ] || [ "$RUNG" = "L3" ]; then
    install_mattergen_vendor
fi
echo "installed checkpoint-free $RUNG reference solution in $APP_DIR" >&2
if [ "$RUNG" = "L3" ]; then
    echo "source identity: 4fee5c47a513cedbbf984ecebb742413ae6c6cc6228b08e9e151618b1cf595fe" >&2
fi
