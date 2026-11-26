package tw.edu.ntust.airquality_app

import android.content.Intent
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel

// Exposes to Dart (channel "aq/native"):
//   nativeLibraryDir -> the app's native library directory (where LiteRT's runtime library is installed)
//   launchExtras     -> the string extras of the launching intent, so a batch run can be started over adb:
//                       adb shell am start -n tw.edu.ntust.airquality_app/.MainActivity --es mode batch ...
class MainActivity : FlutterActivity() {
    override fun onCreate(savedInstanceState: android.os.Bundle?) {
        super.onCreate(savedInstanceState)
        // Keep the screen on while the app is in front: measurement jobs run unattended and the phones' maximum sleep
        // timeout (10 min on the Redmi) would otherwise lock the screen mid-run. Only affects this app's window.
        window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, "aq/native").setMethodCallHandler { call, result ->
            when (call.method) {
                "nativeLibraryDir" -> result.success(applicationInfo.nativeLibraryDir)
                "launchExtras" -> result.success(stringExtras(intent))
                "deviceInfo" -> result.success(
                    "${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL} " +
                        "(Android ${android.os.Build.VERSION.RELEASE}, SDK ${android.os.Build.VERSION.SDK_INT}, " +
                        "SoC ${if (android.os.Build.VERSION.SDK_INT >= 31) android.os.Build.SOC_MODEL else "?"})"
                )
                "decodeJpeg" -> {
                    // Android's own JPEG decoder (Skia + libjpeg-turbo), closer to the training decoder (PIL/libjpeg)
                    // than a pure-Dart decoder. Returns packed RGB bytes, row-major.
                    val path = call.arguments as String
                    val opts = android.graphics.BitmapFactory.Options().apply {
                        inPreferredConfig = android.graphics.Bitmap.Config.ARGB_8888
                    }
                    val bmp = android.graphics.BitmapFactory.decodeFile(path, opts)
                    if (bmp == null) {
                        result.error("DECODE", "cannot decode $path", null)
                    } else {
                        val w = bmp.width
                        val h = bmp.height
                        val px = IntArray(w * h)
                        bmp.getPixels(px, 0, w, 0, 0, w, h)
                        bmp.recycle()
                        val rgb = ByteArray(w * h * 3)
                        for (i in 0 until w * h) {
                            val c = px[i]
                            rgb[3 * i] = (c shr 16 and 0xff).toByte()
                            rgb[3 * i + 1] = (c shr 8 and 0xff).toByte()
                            rgb[3 * i + 2] = (c and 0xff).toByte()
                        }
                        result.success(mapOf("w" to w, "h" to h, "rgb" to rgb))
                    }
                }
                else -> result.notImplemented()
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)  // a second `am start` with new extras is visible to the next launchExtras call
    }

    private fun stringExtras(i: Intent?): Map<String, String> {
        val out = HashMap<String, String>()
        val extras = i?.extras ?: return out
        for (key in extras.keySet()) {
            extras.getString(key)?.let { out[key] = it }
        }
        return out
    }
}
