#!/usr/bin/env bash
# Installs the Android build toolchain for the airquality Flutter app (outside the repo). Idempotent.
#   Flutter 3.47.9 stable (Dart 3.13.7, 2026-10-29; matches the reference app's flutter >=3.44, dart >=3.13.1)
#   Android command-line tools -> SDK platform-tools, platform, build-tools, and the NDK version Flutter pins.
# JDK: Eclipse Temurin 17 in user space (a system Java that is only a JRE, without javac, is rejected by Gradle:
# "does not provide the required capabilities: [JAVA_COMPILER]").
set -euo pipefail
TOOLS="${TOOLS:-$HOME/tools}"
SDK="${ANDROID_SDK_ROOT:-$HOME/Android/Sdk}"
FLUTTER_VER=3.47.9
FLUTTER_URL="https://storage.googleapis.com/flutter_infra_release/releases/stable/linux/flutter_linux_${FLUTTER_VER}-stable.tar.xz"
FLUTTER_SHA=25ed8c3c29d51a7353f2a944310b478af8214920639524b19c50a19e6c044c5a
CMDLINE_URL="https://dl.google.com/android/repository/commandlinetools-linux-9862592_latest.zip"

mkdir -p "$TOOLS" "$SDK"
if [ ! -x "$TOOLS/flutter-$FLUTTER_VER/bin/flutter" ]; then
  echo "== Flutter $FLUTTER_VER"
  curl -fsSL -o "$TOOLS/flutter.tar.xz" "$FLUTTER_URL"
  echo "$FLUTTER_SHA  $TOOLS/flutter.tar.xz" | sha256sum -c -
  mkdir -p "$TOOLS/flutter-$FLUTTER_VER"
  tar -xJf "$TOOLS/flutter.tar.xz" -C "$TOOLS/flutter-$FLUTTER_VER" --strip-components=1
  rm "$TOOLS/flutter.tar.xz"
fi
export PATH="$TOOLS/flutter-$FLUTTER_VER/bin:$PATH"

if [ ! -x "$SDK/cmdline-tools/latest/bin/sdkmanager" ]; then
  echo "== Android command-line tools"
  curl -fsSL -o "$TOOLS/cmdline.zip" "$CMDLINE_URL"
  rm -rf "$TOOLS/cmdline-tmp" && mkdir -p "$TOOLS/cmdline-tmp" "$SDK/cmdline-tools"
  unzip -q "$TOOLS/cmdline.zip" -d "$TOOLS/cmdline-tmp"
  rm -rf "$SDK/cmdline-tools/latest" && mv "$TOOLS/cmdline-tmp/cmdline-tools" "$SDK/cmdline-tools/latest"
  rm -rf "$TOOLS/cmdline-tmp" "$TOOLS/cmdline.zip"
fi
SDKM="$SDK/cmdline-tools/latest/bin/sdkmanager"

# The SDK pieces this Flutter version asks for (compileSdk, NDK) come from its Gradle plugin.
FEXT="$TOOLS/flutter-$FLUTTER_VER/packages/flutter_tools/gradle/src/main/kotlin/FlutterExtension.kt"
NDK_VER="$(sed -n 's/.*val ndkVersion: String = "\([^"]*\)".*/\1/p' "$FEXT" | head -1)"
COMPILE_SDK="$(sed -n 's/.*val compileSdkVersion: Int = \([0-9]*\).*/\1/p' "$FEXT" | head -1)"
echo "== Flutter wants compileSdk=$COMPILE_SDK ndk=$NDK_VER"
"$SDKM" --sdk_root="$SDK" --licenses   # read and accept the Android SDK licences yourself
"$SDKM" --sdk_root="$SDK" --install "platform-tools" "platforms;android-$COMPILE_SDK" "build-tools;$COMPILE_SDK.0.0" \
  "ndk;$NDK_VER" "cmake;3.22.1"

if [ ! -x "$TOOLS/jdk-17/bin/javac" ]; then
  echo "== Temurin JDK 17"
  META=$(curl -fsSL "https://api.adoptium.net/v3/assets/latest/17/hotspot?os=linux&architecture=x64&image_type=jdk&vendor=eclipse")
  URL=$(echo "$META" | python3 -c "import json,sys; print(json.load(sys.stdin)[0]['binary']['package']['link'])")
  SHA=$(echo "$META" | python3 -c "import json,sys; print(json.load(sys.stdin)[0]['binary']['package']['checksum'])")
  curl -fsSL -o "$TOOLS/jdk17.tar.gz" "$URL"
  echo "$SHA  $TOOLS/jdk17.tar.gz" | sha256sum -c -
  mkdir -p "$TOOLS/jdk-17" && tar -xzf "$TOOLS/jdk17.tar.gz" -C "$TOOLS/jdk-17" --strip-components=1
  rm "$TOOLS/jdk17.tar.gz"
fi
flutter config --jdk-dir "$TOOLS/jdk-17" > /dev/null
flutter config --no-analytics --android-sdk "$SDK" > /dev/null
flutter --disable-analytics > /dev/null 2>&1 || true
flutter doctor --android-licenses || true   # interactive, as above
flutter doctor -v | sed -n '1,40p'
echo "TOOLCHAIN READY: flutter $FLUTTER_VER, sdk $SDK, ndk $NDK_VER"
