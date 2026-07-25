#!/usr/bin/env bash

set -euo pipefail

version=''
image_tag=''

while [ "$#" -gt 0 ]; do
    case "$1" in
        --version)
            version="$2"
            shift 2
            ;;
        --image-tag)
            image_tag="$2"
            shift 2
            ;;
        *)
            echo "unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if [ -z "$version" ]; then
    echo '--version is required' >&2
    exit 1
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
control_version="$(sed -n \
    "s/^default_version = '\(.*\)'$/\1/p" \
    "${repo_root}/ii42.control")"
if [ "$version" != "$control_version" ]; then
    echo "Docker version ${version} does not match ii42.control " \
        "version ${control_version}" >&2
    exit 1
fi
onnxruntime_version="$(tr -d '[:space:]' \
    <"${repo_root}/packaging/onnxruntime.version")"
arch="$(uname -m)"
os_name="$(uname -s | tr '[:upper:]' '[:lower:]')"

if [ -z "$image_tag" ]; then
    image_tag="ii42:pg18-v${version}"
fi

package_name="ii42-v${version}-docker-pg18-${os_name}-${arch}"
dist_dir="${repo_root}/dist"
archive_path="${dist_dir}/${package_name}.tar.gz"
checksum_path="${archive_path}.sha256"

rm -rf "$archive_path" "$checksum_path"
mkdir -p "$dist_dir"

docker build \
    --pull \
    --build-arg "II42_VERSION=${version}" \
    --build-arg "ONNXRUNTIME_VERSION=${onnxruntime_version}" \
    --file "${repo_root}/packaging/docker/postgres18/Dockerfile" \
    --tag "${image_tag}" \
    "${repo_root}"

docker save "${image_tag}" | gzip -c >"${archive_path}"

if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$archive_path" >"$checksum_path"
elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$archive_path" >"$checksum_path"
else
    echo 'no sha256 checksum tool available' >&2
    exit 1
fi

echo "$archive_path"
