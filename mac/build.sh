#!/bin/bash
# Build llmcmd.app (llmcmd for Siri), install it in ~/Applications and start it.
# Needs Xcode (the full app, not only the command line tools).
#   ./build.sh                     signed to run on this Mac only
#   SIGN="Apple Development" ./build.sh   signed with your Apple ID's certificate
set -euo pipefail
cd "$(dirname "$0")"

if ! xcodebuild -version >/dev/null 2>&1; then
    echo "xcodebuild doesn't work. Install Xcode from the App Store, then run:"
    echo "  sudo xcode-select -s /Applications/Xcode.app"
    exit 1
fi

echo "Building …"
xcodebuild -project LlmcmdSiri.xcodeproj -target LlmcmdSiri -configuration Release \
    SYMROOT="$PWD/build" CODE_SIGN_IDENTITY="${SIGN:--}" build -quiet

APP="$PWD/build/Release/llmcmd.app"
DEST="$HOME/Applications/llmcmd.app"
mkdir -p "$HOME/Applications"
osascript -e 'quit app id "io.github.oxdeedee.llmcmd.siri"' 2>/dev/null || true
rm -rf "$DEST"
cp -R "$APP" "$DEST"

# tell macOS (and so Siri and Shortcuts) about the app and its actions
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$DEST"
open "$DEST"

echo
echo "Installed: $DEST"
echo "Click the waveform icon in the menu bar: add your project folders and check the llmcmd path."
echo "Then try: \"Hey Siri, ask llmcmd\""
