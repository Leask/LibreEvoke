# Public distribution identity; PostgreSQL still installs the evoke extension.

readonly LIBEVOKE_NAME='LibEvoke'
readonly LIBEVOKE_SLUG='libevoke'

libevoke_tag_version() {
    local tag="${1:?release tag is required}"
    if [[ ! "$tag" =~ ^${LIBEVOKE_SLUG}-v[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        printf 'expected a %s-vX.Y.Z release tag, got %s\n' \
            "$LIBEVOKE_SLUG" "$tag" >&2
        return 1
    fi
    printf '%s\n' "${tag#"${LIBEVOKE_SLUG}-v"}"
}

libevoke_registry_image() {
    local owner
    owner="$(printf '%s' "${1:?registry owner is required}" |
        tr '[:upper:]' '[:lower:]')"
    if [[ ! "$owner" =~ ^[a-z0-9]+(-[a-z0-9]+)*$ ]]; then
        printf 'invalid registry owner: %s\n' "$owner" >&2
        return 1
    fi
    printf 'ghcr.io/%s/%s\n' "$owner" "$LIBEVOKE_SLUG"
}
