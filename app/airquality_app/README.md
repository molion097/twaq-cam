# airquality_app

Flutter app that runs an exported TWAQ-Cam network with LiteRT on the phone CPU: it reads a frame (JPEG) and the hourly
weather, preprocesses them as the Python pipeline does (`aq/cache.py`, `aq/data.py`; checked bit for bit by
`test/preprocess_test.dart`) and returns the estimate and its class. It is the tool behind the phone measurements of
the paper (fidelity and latency jobs started over adb by `app/phone_run.sh`).

Build and run: see "On-device inference" in the repository's README (`app/setup_toolchain.sh`, `app/native/build.sh`,
`flutter build apk --release`).
