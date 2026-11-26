// The Dart preprocessing must equal the Python pipeline (code/aq/cache.py + data.py) bit for bit on a lossless
// frame: fixtures from Python (test/fixtures/: a random 1280x695 PNG, the expected NCHW float32 tensor, and PIL's
// NEAREST index sequence). JPEG decoding is deliberately excluded here; it is measured on the phones.
import 'dart:io';
import 'dart:typed_data';

import 'package:airquality_app/src/preprocess.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;

void main() {
  test('PIL NEAREST index sequence matches Python', () {
    final expected = File('test/fixtures/index_1280_224.txt').readAsStringSync().split(' ').map(int.parse).toList();
    expect(pilNearestIndex(1280, 224), expected);
  });

  test('image tensor equals the Python tensor', () {
    final frame = img.decodePng(File('test/fixtures/frame.png').readAsBytesSync())!;
    final bytes = File('test/fixtures/frame_expected.f32').readAsBytesSync();
    final expected = bytes.buffer.asFloat32List(bytes.offsetInBytes, 3 * 224 * 224);
    final got = imageTensor(frame);
    var maxDiff = 0.0;
    for (var i = 0; i < got.length; i++) {
      final d = (got[i] - expected[i]).abs();
      if (d > maxDiff) maxDiff = d;
    }
    expect(maxDiff, lessThan(1e-6));
  });

  test('weather order is taken from the sidecar, never hard-coded', () {
    final spec = ModelSpec.fromJson({
      'model_file': 'm.tflite', 'run_id': 'r', 'target': 'pm25', 'units': 'ug/m3', 'backbone': 's0',
      'inputs': [
        {'name': 'image'},
        {'name': 'weather', 'order': ['humidity', 'temperature', 'wind_speed'], 'mean': [70.0, 25.0, 3.0],
         'std': [10.0, 5.0, 2.0]},
      ],
      'outputs': [
        {'name': 'value'},
        {'name': 'class_logits', 'class_names': ['Good', 'Moderate', 'USG', 'Unhealthy+']},
      ],
    });
    final w = spec.weatherTensor(humidity: 80, temperature: 30, windSpeed: 5);
    expect(w, Float32List.fromList([1.0, 1.0, 1.0]));
    final w2 = spec.weatherTensor(humidity: 70, temperature: 35, windSpeed: 3);
    expect(w2, Float32List.fromList([0.0, 2.0, 0.0]));  // a temperature/humidity swap would show up here
  });
}
