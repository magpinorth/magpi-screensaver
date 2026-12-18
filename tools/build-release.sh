#!/usr/bin/env bash
# Builds a release of Magpi Screensaver and packs it as a zip, on Linux or WSL:
#
#   tools/build-release.sh                       all scenes
#   tools/build-release.sh --exclude life,logo   without the scenes named
#
# Scene names: mandelbrot lorenz attractors lissajous spirograph fourier life logo.
#
# Needs Rust with the x86_64-pc-windows-gnu target and the mingw-w64 cross compiler (on Ubuntu:
# `sudo apt-get install mingw-w64`, `rustup target add x86_64-pc-windows-gnu`), and python3 for the
# zip. The zip goes to dist/; the script prints the SHA-256 of the program and of the zip. Built
# from the same source with the same toolchain, both are meant to come out byte for byte the same.

set -euo pipefail

SCENES="mandelbrot lorenz attractors lissajous spirograph fourier life logo"
TARGET=x86_64-pc-windows-gnu

usage() {
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

exclude=""
while [ $# -gt 0 ]; do
    case "$1" in
        --exclude) [ $# -ge 2 ] || usage 1; exclude="$2"; shift 2 ;;
        --exclude=*) exclude="${1#--exclude=}"; shift ;;
        -h|--help) usage 0 ;;
        *) echo "Unknown argument: $1" >&2; usage 1 ;;
    esac
done

cd "$(dirname "$0")/.."

# The scenes to build: all of them minus the excluded ones.
excluded=()
for name in ${exclude//,/ }; do
    if [[ " $SCENES " != *" $name "* ]]; then
        echo "Unknown scene: $name (scenes: $SCENES)" >&2
        exit 1
    fi
    excluded+=("$name")
done
included=()
for name in $SCENES; do
    [[ " ${excluded[*]-} " == *" $name "* ]] || included+=("$name")
done
if [ ${#included[@]} -eq 0 ]; then
    echo "Every scene is excluded; at least one must be left." >&2
    exit 1
fi

command -v x86_64-w64-mingw32-gcc > /dev/null || {
    echo "x86_64-w64-mingw32-gcc not found: install mingw-w64." >&2
    exit 1
}
rustup target list --installed | grep -qx "$TARGET" || {
    echo "Rust target $TARGET not installed: rustup target add $TARGET" >&2
    exit 1
}

# link-self-contained=no: link the mingw-w64 runtime installed on the system, whose licence is in
# licenses/, not the start-up files that come with Rust's target. --no-insert-timestamp: no link
# time in the program, so that the same source gives the same file. --remap-path-prefix: keep the
# builder's home and project folders out of the program.
export RUSTFLAGS="-C link-self-contained=no -C link-arg=-Wl,--no-insert-timestamp \
--remap-path-prefix=$HOME=~ --remap-path-prefix=$PWD=."
features=$(IFS=,; echo "${included[*]}")
cargo build --release --locked --target "$TARGET" --no-default-features --features "$features"

version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -n 1)
name="magpi-screensaver-$version"
if [ ${#excluded[@]} -gt 0 ]; then
    name="$name-no-$(IFS=-; echo "${excluded[*]}")"
fi
exe="target/$TARGET/release/magpi-screensaver.exe"
mkdir -p dist
rm -f "dist/$name.zip"

# The zip: the program as a .scr and the licence files, in a folder named like the zip. Fixed
# dates and order, so that the zip, too, comes out the same each time.
python3 -I - "dist/$name.zip" "$name" "$exe" << 'PY'
import sys, zipfile
out, top, exe = sys.argv[1:]
files = [
    (exe, "magpi-screensaver.scr"),
    ("LICENSE", "LICENSE"),
    ("TRADEMARKS.md", "TRADEMARKS.md"),
    ("THIRD-PARTY-LICENSES", "THIRD-PARTY-LICENSES"),
    ("licenses/COPYRIGHT-library.html", "licenses/COPYRIGHT-library.html"),
]
with zipfile.ZipFile(out, "w") as z:
    for src, dst in files:
        info = zipfile.ZipInfo(f"{top}/{dst}", date_time=(1980, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        with open(src, "rb") as f:
            z.writestr(info, f.read(), compresslevel=9)
PY

echo
echo "Scenes: ${included[*]}"
sha256sum "$exe" | sed 's|  .*|  magpi-screensaver.scr|'
sha256sum "dist/$name.zip"
