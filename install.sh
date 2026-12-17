#!/bin/sh
# Install memrie.
# Usage:
#   curl -fsSL https://memrie.auxlo.xyz/install.sh | sh
#   curl -fsSL https://memrie.auxlo.xyz/install.sh | sh -s -- [VERSION] [--no-modify-path]
# Installs the memrie binary into ~/.local/bin.
set -eu

BASE_URL="${MEMRIE_BASE_URL:-https://memrie.auxlo.xyz}"
TARGET="${MEMRIE_VERSION:-latest}"
NO_MODIFY_PATH=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --no-modify-path) NO_MODIFY_PATH=1; shift ;;
    -h|--help)
      cat <<'EOF'
memrie installer

Usage: curl -fsSL https://memrie.auxlo.xyz/install.sh | sh [-s -- [VERSION] [--no-modify-path]]
  VERSION            Install a specific version (e.g. 0.3.0) instead of latest
  --no-modify-path   Do not add ~/.local/bin to your shell profile
EOF
      exit 0 ;;
    -*) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
    *) TARGET="$1"; shift ;;
  esac
done

TARGET="${TARGET#v}"
TARGET="${TARGET#memrie-v}"

case "$(uname -s)" in
  Linux) os="linux" ;;
  Darwin) os="macos" ;;
  *) printf 'Unsupported operating system: %s.\n' "$(uname -s)" >&2; exit 1 ;;
esac
case "$(uname -m)" in
  x86_64|amd64) arch="amd64" ;;
  arm64|aarch64) arch="arm64" ;;
  *) printf 'Unsupported architecture: %s.\n' "$(uname -m)" >&2; exit 1 ;;
esac
platform="${os}-${arch}"

command -v curl >/dev/null 2>&1 || { printf 'curl is required.\n' >&2; exit 1; }

if [ "$TARGET" = "latest" ]; then
  TARGET="$(curl -fsSL --retry 2 "${BASE_URL}/releases/latest" | tr -d '\r\n[:space:]')"
  case "$TARGET" in
    [0-9]*) ;;
    *) printf 'Failed to resolve the latest memrie version from %s.\n' "$BASE_URL" >&2; exit 1 ;;
  esac
fi

manifest="$(curl -fsSL --retry 2 "${BASE_URL}/releases/${TARGET}/manifest.json")"
field() {
  printf '%s\n' "$manifest" | tr -d ' \n' | sed -n "s/.*\"${platform}\":{[^}]*\"$1\":\"\\([^\"]*\\)\".*/\\1/p"
}
file="$(field file)"
sha="$(field sha256)"
src="$(field url)"
[ -n "$src" ] || src="${BASE_URL}/releases/${TARGET}/${file}"
[ -n "$file" ] && [ -n "$sha" ] || { printf 'No memrie build for %s in %s.\n' "$platform" "$TARGET" >&2; exit 1; }

tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT INT TERM

printf 'Downloading memrie %s (%s)...\n' "$TARGET" "$platform"
curl -fsSL --retry 2 -o "${tmp_dir}/${file}" "$src"

if command -v sha256sum >/dev/null 2>&1; then
  actual="$(sha256sum "${tmp_dir}/${file}" | awk '{print $1}')"
elif command -v shasum >/dev/null 2>&1; then
  actual="$(shasum -a 256 "${tmp_dir}/${file}" | awk '{print $1}')"
else
  printf 'sha256sum or shasum is required to verify the download.\n' >&2; exit 1
fi
[ "$actual" = "$sha" ] || { printf 'Checksum mismatch for %s\n' "$file" >&2; exit 1; }

bin_dir="${HOME}/.local/bin"
mkdir -p "$bin_dir"
chmod 755 "${tmp_dir}/${file}"
mv "${tmp_dir}/${file}" "${bin_dir}/memrie"

case ":${PATH}:" in
  *":${bin_dir}:"*) ;;
  *)
    if [ -z "$NO_MODIFY_PATH" ]; then
      line="export PATH=\"\$HOME/.local/bin:\$PATH\""
      for rc in "$HOME/.profile" "$HOME/.bashrc" "$HOME/.zshrc"; do
        if [ -f "$rc" ] && ! grep -qF '.local/bin' "$rc"; then printf '\n%s\n' "$line" >> "$rc"; fi
      done
      printf 'Added %s to PATH in your shell profile (restart the shell to use it).\n' "$bin_dir"
    fi
    ;;
esac

printf 'Installed memrie %s to %s\n' "$TARGET" "${bin_dir}/memrie"
printf 'Run: %s/memrie --help\n' "$bin_dir"
