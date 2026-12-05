#!/bin/bash
# Cave rescue with the XIAO camera over WiFi and the dog over Bluetooth.
#
#   scripts/rescue-wifi.sh           # dog stands, dashboard shows what it WOULD do
#   scripts/rescue-wifi.sh walk      # dog walks
#
# Before: flash firmware/xiao-esp32s3/camera_test, power the XIAO (power bank), join its WiFi
# network "flybrain-cam" (password flybrain123) on the Mac, switch the dog on.
# Stop with Ctrl-C: the dog lies down. Dashboard: http://127.0.0.1:8771/
#
# Settings below can be overridden, e.g.  DOG=Bittle05 TARGET="person" scripts/rescue-wifi.sh

DOG="${DOG:-BittleCD}"
TARGET="${TARGET:-sunflower, yellow flower, flower}"
CAMERA="${CAMERA:-tcp://192.168.4.1:8888}"

cd "$(dirname "$0")/.." || exit 1

hostport="${CAMERA#tcp://}"
echo "checking the camera at $CAMERA ..."
if ! nc -z -w 3 "${hostport%:*}" "${hostport##*:}"; then
  echo "camera not reachable: is the Mac on the WiFi network flybrain-cam, and the XIAO powered?"
  exit 1
fi
echo "camera OK"

extra=()
if [ "$1" = "walk" ]; then
  extra=(--i-have-space)
  echo "THE DOG WILL WALK. Ctrl-C stops it (it lies down)."
else
  echo "observe only: the dog stands. Run with 'walk' to let it walk."
fi

exec uv run flybrain-bittle ble-run -- uv run \
  --with ultralytics --with git+https://github.com/ultralytics/CLIP.git \
  python -m cave_rescue.cli --ble "$DOG" --camera-port "$CAMERA" \
  --target "$TARGET" --mirror --open "${extra[@]}"
