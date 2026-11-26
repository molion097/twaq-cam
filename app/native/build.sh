#!/usr/bin/env bash
# Builds libaq_litert.so (arm64-v8a) into the Flutter app's jniLibs.
# Links against libLiteRt.so from Google's Maven AAR com.google.ai.edge.litert:litert:2.3.2 (sha256-pinned below) and
# compiles against the LiteRT 2.3.2 C API headers, downloaded from github.com/google-ai-edge/LiteRT at tag v2.3.2
# (Apache-2.0; not part of this repository) and checked against litert_headers.sha256.
# The app packages libLiteRt.so from the Maven AAR itself (android/app/build.gradle.kts); this script only needs it to
# link.
# usage: native/build.sh [<jniLibs/arm64-v8a dir>]     env: ANDROID_NDK_HOME (default: the NDK Flutter pins)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
APP="$(cd "$HERE/.." && pwd)"
DEST="${1:-$APP/airquality_app/android/app/src/main/jniLibs/arm64-v8a}"
DL="$HERE/build"
MAVEN=https://dl.google.com/dl/android/maven2/com/google/ai/edge/litert
LITERT_AAR_SHA=4d1f26b47f89e501940cbfb6e165faf3e600a7213af02e9816d39a49614bf702
LITERT_SO_SHA=6acacb3cb6b96b5a4f23b45d7bb8df2b305458ec894d62f646224b73d180dbd5
LITERT_COMMIT=d30595a09f74b4c4c4f669eafeb26928a92deb5a   # tag v2.3.2 of github.com/google-ai-edge/LiteRT
NDK="${ANDROID_NDK_HOME:-$HOME/Android/Sdk/ndk/28.2.13676358}"
CC="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android26-clang"
[ -x "$CC" ] || { echo "build.sh: NDK compiler not found: $CC" >&2; exit 1; }

mkdir -p "$DL" "$DEST"
if [ ! -f "$DL/litert-2.3.2.aar" ]; then
  curl -fsSL -o "$DL/litert-2.3.2.aar.part" "$MAVEN/litert/2.3.2/litert-2.3.2.aar"
  mv "$DL/litert-2.3.2.aar.part" "$DL/litert-2.3.2.aar"
fi
echo "$LITERT_AAR_SHA  $DL/litert-2.3.2.aar" | sha256sum -c --quiet -
rm -rf "$DL/aar" && mkdir -p "$DL/aar"
unzip -q -o "$DL/litert-2.3.2.aar" 'jni/arm64-v8a/libLiteRt.so' -d "$DL/aar"
echo "$LITERT_SO_SHA  $DL/aar/jni/arm64-v8a/libLiteRt.so" | sha256sum -c --quiet -

INC="$DL/inc"
while read -r _ path; do
  [ -f "$INC/$path" ] && continue
  mkdir -p "$INC/$(dirname "$path")"
  curl -fsSL -o "$INC/$path" "https://raw.githubusercontent.com/google-ai-edge/LiteRT/$LITERT_COMMIT/$path"
done < "$HERE/litert_headers.sha256"
(cd "$INC" && sha256sum -c --quiet "$HERE/litert_headers.sha256")
mkdir -p "$INC/litert/build_common"   # litert_common.h includes a header that Bazel generates; an empty one suffices
printf '#pragma once\n' > "$INC/litert/build_common/build_config.h"

"$CC" -shared -fPIC -O2 -std=c11 -Wall -Wextra -Werror -fvisibility=hidden \
  -I"$INC" "$HERE/aq_litert.c" -L"$DL/aar/jni/arm64-v8a" -lLiteRt -Wl,-z,max-page-size=16384 \
  -o "$DEST/libaq_litert.so"
"$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-nm" -D --defined-only "$DEST/libaq_litert.so" | grep -E " T aq_" \
  | awk '{print "exported:", $3}'
echo "built $DEST/libaq_litert.so"
