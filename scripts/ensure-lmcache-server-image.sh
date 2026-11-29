#!/usr/bin/env bash
set -euo pipefail

# Print the LMCache server image reference that client builds should take their
# payload from.
#
# Reuse is keyed on the moving ":latest" tag, not on the repository revision:
# most commits do not touch LMCache, so rebuilding the server on every commit
# would be waste. The build produces two tags - ":latest" and ":<short-rev>" -
# and ":latest" is what this script hands out and what the deployments run.
#
# Rebuild only when:
#   * ":latest" does not exist yet, or
#   * REBUILD_LMCACHE_IMAGE=1 is set.
#
# If ":latest" was built at a different revision, a note is printed, because that
# is the one case worth a human glance: the pinned payload digest or the patch
# series may have moved since. It is a note, not a rebuild.
#
# stdout carries nothing but the image reference, so callers do:
#     LMCACHE_SERVER_IMAGE=$(scripts/ensure-lmcache-server-image.sh)
# Everything else goes to stderr.

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ENGINE=${CONTAINER_ENGINE:-podman}
REVISION=$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo nogit)
INPUTS_SHA=$(
  {
    cat "$REPO_ROOT/manifests/lmcache.env"
    cat "$REPO_ROOT/scripts/apply-lmcache-patches.sh"
    cat "$REPO_ROOT/patches/lmcache/series"
    while IFS= read -r patch_name; do
      [[ -n "$patch_name" && ${patch_name:0:1} != "#" ]] || continue
      cat "$REPO_ROOT/patches/lmcache/$patch_name"
    done < "$REPO_ROOT/patches/lmcache/series"
  } | sha256sum | awk '{print $1}'
)
IMAGE_BASE=${LMCACHE_SERVER_IMAGE_BASE:-localhost/lmcache-server}
LATEST="$IMAGE_BASE:latest"

reuse=0
if [[ ${REBUILD_LMCACHE_IMAGE:-0} != 1 ]] && "$ENGINE" image exists "$LATEST" >/dev/null 2>&1; then
  built_rev=$("$ENGINE" image inspect --format '{{index .Labels "org.opencontainers.image.revision"}}' "$LATEST" 2>/dev/null || true)
  built_inputs=$("$ENGINE" image inspect --format '{{index .Labels "io.canoziia.lmcache.inputs-sha256"}}' "$LATEST" 2>/dev/null || true)
  if [[ -n $built_inputs && $built_inputs == "$INPUTS_SHA" ]]; then
    reuse=1
  else
    echo "note: $LATEST LMCache inputs changed (${built_inputs:-missing} -> $INPUTS_SHA); rebuilding." >&2
  fi
fi

if [[ $reuse == 1 ]]; then
  if [[ -n $built_rev && $built_rev != "$REVISION" ]]; then
    echo "note: $LATEST was built at revision $built_rev, repository is at $REVISION (LMCache inputs unchanged)." >&2
  fi
  echo "Reusing LMCache server image $LATEST (built at ${built_rev:-unknown})" >&2
else
  echo "Building LMCache server image $LATEST (at revision $REVISION)" >&2
  "$REPO_ROOT/scripts/build-lmcache-server-image.sh" >&2
fi

echo "$LATEST"
