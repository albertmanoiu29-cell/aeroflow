#!/usr/bin/env bash
# AeroFlow Studio - macOS disk image:  dist/AeroFlowStudio-<version>-macOS.dmg  with "AeroFlow Studio.app"
#
# Drag the app to Applications. On first start it builds its private environment in
# ~/Library/Application Support/AeroFlow Studio/venv with Python 3.10-3.14 (python.org or Homebrew; needs internet
# once, about 5 minutes), then starts in seconds. The app is not notarised: the first time, right-click it and
# choose Open (or allow it in System Settings ▸ Privacy & Security).
# Run on macOS (uses sips, iconutil and hdiutil). Usage: packaging/build_macos.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$here")"
version="$(sed -n 's/^APP_VERSION: Final\[str\] = "\([0-9.]*\)"/\1/p' "$root/config/settings.py")"
[ -n "$version" ] || { echo "APP_VERSION not found" >&2; exit 1; }
dist="$root/dist"
stage="$dist/macos"
app="$stage/AeroFlow Studio.app"
rm -rf "$stage"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources/app"

for d in config core ui utils visualization; do
  mkdir -p "$app/Contents/Resources/app/$d"
  cp "$root/$d"/*.py "$app/Contents/Resources/app/$d/"
done
cp "$root/main.py" "$root/requirements.txt" "$root/README.md" "$app/Contents/Resources/app/"

# icon: .ico -> 1024 px PNG -> iconset -> .icns
python3 - "$here/aeroflow.ico" "$stage/icon.png" <<'PY'
import sys
from PIL import Image
im = Image.open(sys.argv[1])
im.size = max(im.info.get("sizes", [im.size]))
im.convert("RGBA").resize((1024, 1024), Image.LANCZOS).save(sys.argv[2])
PY
iconset="$stage/AeroFlow.iconset"
mkdir -p "$iconset"
for s in 16 32 128 256 512; do
  sips -z $s $s "$stage/icon.png" --out "$iconset/icon_${s}x${s}.png" >/dev/null
  sips -z $((s * 2)) $((s * 2)) "$stage/icon.png" --out "$iconset/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$iconset" -o "$app/Contents/Resources/AeroFlow.icns"

cat > "$app/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>AeroFlow Studio</string>
  <key>CFBundleDisplayName</key><string>AeroFlow Studio</string>
  <key>CFBundleIdentifier</key><string>io.github.aeroflow.studio</string>
  <key>CFBundleVersion</key><string>$version</string>
  <key>CFBundleShortVersionString</key><string>$version</string>
  <key>CFBundleExecutable</key><string>AeroFlow</string>
  <key>CFBundleIconFile</key><string>AeroFlow</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
EOF

cat > "$app/Contents/MacOS/AeroFlow" <<'EOF'
#!/bin/bash
# First start: build the private Python environment, then run the program.
here="$(cd "$(dirname "$0")/.." && pwd)"
app="$here/Resources/app"
data="$HOME/Library/Application Support/AeroFlow Studio"
venv="$data/venv"
stamp="$venv/.requirements-$(md5 -q "$app/requirements.txt" | cut -c1-12)"
say() { osascript -e "display notification \"$1\" with title \"AeroFlow Studio\"" >/dev/null 2>&1; }
if [ ! -f "$stamp" ]; then
  py=""
  for c in /Library/Frameworks/Python.framework/Versions/3.1{2,3,1,4,0}/bin/python3 /opt/homebrew/bin/python3 \
           /usr/local/bin/python3 python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,14) else 1)' 2>/dev/null; then
      py="$c"; break
    fi
  done
  if [ -z "$py" ]; then
    osascript -e 'display dialog "AeroFlow Studio needs Python 3.10 to 3.14. Install it from python.org (macOS installer), then open the app again." buttons {"OK"} with icon caution' >/dev/null
    open "https://www.python.org/downloads/macos/"
    exit 1
  fi
  say "First start: installing the libraries (about 5 minutes, needs internet)…"
  mkdir -p "$data"
  rm -rf "$venv"
  "$py" -m venv "$venv" && "$venv/bin/python" -m pip install --upgrade pip wheel > "$data/setup.log" 2>&1 &&
    "$venv/bin/python" -m pip install -r "$app/requirements.txt" >> "$data/setup.log" 2>&1 || {
      osascript -e "display dialog \"Library installation failed. See $data/setup.log\" buttons {\"OK\"} with icon stop" >/dev/null
      exit 1; }
  touch "$stamp"
fi
exec "$venv/bin/python" "$app/main.py" "$@"
EOF
chmod +x "$app/Contents/MacOS/AeroFlow"

ln -s /Applications "$stage/Applications"
rm -rf "$iconset" "$stage/icon.png"
out="$dist/AeroFlowStudio-$version-macOS.dmg"
rm -f "$out"
hdiutil create -volname "AeroFlow Studio $version" -srcfolder "$stage" -ov -format UDZO "$out"
echo "Disk image: $out"
