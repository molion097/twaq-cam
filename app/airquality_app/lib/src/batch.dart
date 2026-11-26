// Batch and latency jobs, started over adb with intent extras (no tapping):
//   adb shell am start -n tw.edu.ntust.airquality_app/.MainActivity \
//       --es mode batch --es model <run_id> --es set <name> --es input jpeg|tensor
//       [--es decoder native|dart (JPEG; default native)]
//   adb shell am start -n tw.edu.ntust.airquality_app/.MainActivity --es mode latency --es model <run_id> \
//       --es n 100 --es warm 10
// The model always runs on LiteRT's CPU path.
// Files (app-specific external storage, pushed/pulled with adb; <files> = /sdcard/Android/data/<package>/files):
//   <files>/models/<run_id>.tflite + <run_id>.json            (aq.export output)
//   <files>/batch/<set>/frames.csv                             (name,humidity,temperature,wind_speed)
//   <files>/batch/<set>/images/<name>                          (input=jpeg: the camera frames)
//   <files>/batch/<set>/tensors/<name>.f32                     (input=tensor: 3*224*224 float32 LE, from Python)
//   <files>/results/<run_id>__cpu__<set>__<tensor|jpeg-DECODER>.csv   (output: one row per frame)
//   <files>/results/gate.log                                   (append-only: boot, start, done or error lines)
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/services.dart';

import 'litert.dart';
import 'preprocess.dart';

class JobContext {
  final String filesDir, nativeLibDir, device;
  JobContext(this.filesDir, this.nativeLibDir, this.device);
}

void gateLog(String filesDir, String line) {
  final dir = Directory('$filesDir/results')..createSync(recursive: true);
  File('${dir.path}/gate.log')
      .writeAsStringSync('${DateTime.now().toIso8601String()}\t$line\n', mode: FileMode.append, flush: true);
}

List<Map<String, String>> _readCsv(String path) {
  final lines = File(path).readAsLinesSync().where((l) => l.trim().isNotEmpty).toList();
  final header = lines.first.split(',').map((s) => s.trim()).toList();
  return [
    for (final l in lines.skip(1))
      {for (var i = 0; i < header.length; i++) header[i]: l.split(',')[i].trim()}
  ];
}

Float32List _readTensor(String path) {
  final bytes = File(path).readAsBytesSync();
  if (bytes.length != 3 * 224 * 224 * 4) throw FormatException('$path: ${bytes.length} bytes');
  return bytes.buffer.asFloat32List(bytes.offsetInBytes, 3 * 224 * 224);
}

double _median(List<double> v) {
  final s = [...v]..sort();
  return s.length.isOdd ? s[s.length ~/ 2] : (s[s.length ~/ 2 - 1] + s[s.length ~/ 2]) / 2;
}

/// Runs one job; returns a one-line summary. Runs entirely in the calling isolate (load and run on one thread);
/// [token] lets a background isolate reach the native JPEG decoder (decoder=native).
Future<String> runJob(Map<String, String> ex, JobContext ctx, {RootIsolateToken? token}) async {
  final mode = ex['mode']!, runId = ex['model']!, decoder = ex['decoder'] ?? 'native';
  const runTag = 'cpu';
  final files = ctx.filesDir;
  final spec = ModelSpec.readFile('$files/models/$runId.json');
  litertInit(ctx.nativeLibDir);
  final sw = Stopwatch()..start();
  final modelPath = '$files/models/${spec.modelFile}';
  final AqModel model;
  try {
    model = AqModel.load(modelPath);
  } catch (e) {  // a model that cannot be loaded or compiled must still end the job with a log line
    gateLog(files, 'error\t$mode\t$runId\t$runTag\tload: $e');
    rethrow;
  }
  final loadMs = sw.elapsedMicroseconds / 1000.0;
  gateLog(files, 'start\t$mode\t$runId\t$runTag\tdevice=${ctx.device}\tload_ms=${loadMs.toStringAsFixed(1)}');
  try {
    if (mode == 'latency') {
      final n = int.parse(ex['n'] ?? '100'), warm = int.parse(ex['warm'] ?? '10');
      final x = Float32List(3 * 224 * 224), w = Float32List(3);
      final times = <double>[];
      for (var i = 0; i < warm + n; i++) {
        final t = Stopwatch()..start();
        model.run(x, w);
        if (i >= warm) times.add(t.elapsedMicroseconds / 1000.0);
      }
      final line = 'latency\t$runId\t$runTag\tn=$n\twarm=$warm\tmedian_ms=${_median(times).toStringAsFixed(2)}'
          '\tmin_ms=${(times.reduce((a, b) => a < b ? a : b)).toStringAsFixed(2)}'
          '\tfirst_load_ms=${loadMs.toStringAsFixed(1)}';
      gateLog(files, 'done\t$line');
      return line;
    }
    final set = ex['set']!, input = ex['input'] ?? 'jpeg';
    final inputTag = input == 'jpeg' ? 'jpeg-$decoder' : input;
    MethodChannel? native;
    if (input == 'jpeg' && decoder == 'native') {
      BackgroundIsolateBinaryMessenger.ensureInitialized(token!);
      native = const MethodChannel('aq/native');
    }
    final rows = _readCsv('$files/batch/$set/frames.csv');
    final outPath = '$files/results/${runId}__${runTag}__${set}__$inputTag.csv';
    final out = StringBuffer('name,value,class,${[for (var k = 0; k < model.numClasses; k++) 'logit$k'].join(',')}'
        ',preprocess_ms,infer_ms\n');
    for (final r in rows) {
      final name = r['name']!;
      final t0 = Stopwatch()..start();
      final Float32List x;
      if (input == 'tensor') {
        x = _readTensor('$files/batch/$set/tensors/$name.f32');
      } else if (native != null) {
        final m = (await native.invokeMapMethod<String, dynamic>('decodeJpeg', '$files/batch/$set/images/$name'))!;
        x = imageTensorFromRgb(m['rgb'] as Uint8List, m['w'] as int, m['h'] as int);
      } else {
        x = imageTensor(decodeJpegFile('$files/batch/$set/images/$name'));
      }
      final w = spec.weatherTensor(
          humidity: double.parse(r['humidity']!),
          temperature: double.parse(r['temperature']!),
          windSpeed: double.parse(r['wind_speed']!));
      final preMs = t0.elapsedMicroseconds / 1000.0;
      final t1 = Stopwatch()..start();
      final p = model.run(x, w);
      final infMs = t1.elapsedMicroseconds / 1000.0;
      out.writeln('$name,${p.value},${p.classIndex},${p.logits.join(',')},'
          '${preMs.toStringAsFixed(2)},${infMs.toStringAsFixed(2)}');
    }
    File(outPath).writeAsStringSync(out.toString(), flush: true);
    final line = 'batch\t$runId\t$runTag\t$set\t$inputTag\tn=${rows.length}\t${outPath.split('/').last}';
    gateLog(files, 'done\t$line');
    return line;
  } catch (e) {
    gateLog(files, 'error\t$mode\t$runId\t$runTag\t$e');
    rethrow;
  } finally {
    model.close();
  }
}
