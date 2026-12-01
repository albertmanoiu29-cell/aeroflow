#!/usr/bin/env bash
# AeroFlow Studio - Linux AppImage:  dist/AeroFlowStudio-<version>-x86_64.AppImage
#
# One file that runs on any x86-64 Linux with Python 3.10-3.14 (python3 and python3-venv): on first start it builds
# its private environment in ~/.local/share/aeroflow-studio/venv (needs internet once, about 5 minutes), then
# starts in seconds. Settings and data stay in the usual per-user folders.
# Requirements to build: bash, python3 (with Pillow for the icon), curl or wget. Usage: packaging/build_appimage.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$here")"
version="$(sed -n 's/^APP_VERSION: Final\[str\] = "\([0-9.]*\)"/\1/p' "$root/config/settings.py")"
[ -n "$version" ] || { echo "APP_VERSION not found" >&2; exit 1; }
dist="$root/dist"
appdir="$dist/AppDir"
rm -rf "$appdir"
mkdir -p "$appdir/usr/share/aeroflow" "$appdir/usr/share/icons/hicolor/256x256/apps"

# application sources
for d in config core ui utils visualization; do
  mkdir -p "$appdir/usr/share/aeroflow/$d"
  cp "$root/$d"/*.py "$appdir/usr/share/aeroflow/$d/"
done
cp "$root/main.py" "$root/requirements.txt" "$root/requirements-gpu.txt" "$root/README.md" "$appdir/usr/share/aeroflow/"

# icon (PNG from the Windows .ico)
python3 - "$here/aeroflow.ico" "$appdir/aeroflow.png" <<'PY'
import sys
from PIL import Image
im = Image.open(sys.argv[1])
im.size = max(im.info.get("sizes", [im.size]))
im.convert("RGBA").resize((256, 256)).save(sys.argv[2])
PY
cp "$appdir/aeroflow.png" "$appdir/usr/share/icons/hicolor/256x256/apps/aeroflow.png"

cat > "$appdir/aeroflow.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=AeroFlow Studio
Comment=Aerodynamics simulation studio
Exec=AppRun %F
Icon=aeroflow
Categories=Science;Education;Engineering;
MimeType=model/stl;
Terminal=false
X-AppImage-Version=$version
EOF

cat > "$appdir/AppRun" <<'EOF'
#!/usr/bin/env bash
# First start: build the private Python environment, then run the program.
set -u
here="$(dirname "$(readlink -f "$0")")"
app="$here/usr/share/aeroflow"
data="${XDG_DATA_HOME:-$HOME/.local/share}/aeroflow-studio"
venv="$data/venv"
stamp="$venv/.requirements-$(md5sum "$app/requirements.txt" | cut -c1-12)"
notify() { command -v notify-send >/dev/null 2>&1 && notify-send "AeroFlow Studio" "$1"; echo "$1"; }
if [ ! -f "$stamp" ]; then
  py=""
  for c in python3.12 python3.13 python3.11 python3.14 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,14) else 1)'; then
      py="$c"; break
    fi
  done
  if [ -z "$py" ]; then
    notify "Python 3.10-3.14 is needed: install python3 and python3-venv with your package manager."
    exit 1
  fi
  notify "First start: installing the libraries (about 5 minutes, needs internet)…"
  mkdir -p "$data"
  rm -rf "$venv"
  if ! "$py" -m venv "$venv" >/dev/null 2>&1; then
    # stock Debian / Ubuntu ship venv without ensurepip (python3-venv): make the environment bare, then fetch pip
    rm -rf "$venv"
    "$py" -m venv --without-pip "$venv" &&
      { curl -fsSL https://bootstrap.pypa.io/get-pip.py || wget -qO- https://bootstrap.pypa.io/get-pip.py; } |
        "$venv/bin/python" - > "$data/setup.log" 2>&1 ||
      { notify "Could not create the environment: install python3-venv (sudo apt install python3-venv)."; exit 1; }
  fi
  "$venv/bin/python" -m pip install --upgrade pip wheel >> "$data/setup.log" 2>&1 &&
    "$venv/bin/python" -m pip install -r "$app/requirements.txt" >> "$data/setup.log" 2>&1 ||
    { notify "Library installation failed: see $data/setup.log"; exit 1; }
  if command -v nvidia-smi >/dev/null 2>&1; then
    "$venv/bin/python" -m pip install -r "$app/requirements-gpu.txt" >> "$data/setup.log" 2>&1 || true
  fi
  touch "$stamp"
fi
exec "$venv/bin/python" "$app/main.py" "$@"
EOF
chmod +x "$appdir/AppRun"

tool="$dist/appimagetool-x86_64.AppImage"
if [ ! -x "$tool" ]; then
  url="https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"
  (curl -fsSL -o "$tool" "$url" || wget -q -O "$tool" "$url")
  chmod +x "$tool"
fi
out="$dist/AeroFlowStudio-$version-x86_64.AppImage"
ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 "$tool" --no-appstream "$appdir" "$out"
echo "AppImage: $out"
