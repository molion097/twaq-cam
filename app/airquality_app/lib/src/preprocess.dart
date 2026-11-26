// Image and weather preprocessing, identical to the Python pipeline (aq/cache.py + data.py + export.py):
//   full frame -> 224x224 with PIL's NEAREST index rule -> RGB/255 -> (x - mean) / std per channel, NCHW float32;
//   weather -> (raw - mean) / std in the sidecar's order ([humidity, temperature, wind_speed]).
// The weather order comes only from the model's sidecar, never from the app code.
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:image/image.dart' as img;

/// Source indices PIL's NEAREST resize reads along one axis: x starts at s/2 and advances by s = nIn/nOut in double
/// precision; index = x truncated. (Same rule as aq.data.pil_nearest_index, checked against PIL for 150-1299 -> 224.)
List<int> pilNearestIndex(int nIn, int nOut) {
  final s = nIn / nOut;
  var x = s * 0.5;
  final out = List<int>.filled(nOut, 0);
  for (var k = 0; k < nOut; k++) {
    out[k] = x.toInt();
    x += s;
  }
  return out;
}

const imagenetMean = [0.485, 0.456, 0.406];
const imagenetStd = [0.229, 0.224, 0.225];

/// Decoded RGB frame -> NCHW float32 tensor (3 x 224 x 224).
Float32List imageTensor(img.Image frame) {
  final rgb = frame.numChannels == 3 && frame.format == img.Format.uint8 ? frame : frame.convert(numChannels: 3);
  return imageTensorFromRgb(Uint8List.fromList(rgb.getBytes(order: img.ChannelOrder.rgb)), rgb.width, rgb.height);
}

/// Packed row-major RGB bytes (e.g. from Android's own JPEG decoder) -> NCHW float32 tensor (3 x 224 x 224).
Float32List imageTensorFromRgb(Uint8List rgb, int width, int height) {
  if (rgb.length != width * height * 3) throw ArgumentError('rgb has ${rgb.length} bytes for ${width}x$height');
  final rows = pilNearestIndex(height, 224);
  final cols = pilNearestIndex(width, 224);
  final out = Float32List(3 * 224 * 224);
  const plane = 224 * 224;
  for (var y = 0; y < 224; y++) {
    final rowBase = rows[y] * width;
    for (var x = 0; x < 224; x++) {
      final s = (rowBase + cols[x]) * 3;
      final i = y * 224 + x;
      out[i] = ((rgb[s] / 255.0) - imagenetMean[0]) / imagenetStd[0];
      out[plane + i] = ((rgb[s + 1] / 255.0) - imagenetMean[1]) / imagenetStd[1];
      out[2 * plane + i] = ((rgb[s + 2] / 255.0) - imagenetMean[2]) / imagenetStd[2];
    }
  }
  return out;
}

img.Image decodeJpegFile(String path) {
  final im = img.decodeJpg(File(path).readAsBytesSync());
  if (im == null) throw FormatException('cannot decode $path');
  return im;
}

/// The model sidecar written by aq.export (one per .tflite).
class ModelSpec {
  final String modelFile, runId, target, units, backbone;
  final List<String> weatherOrder, classNames;
  final List<double> weatherMean, weatherStd;

  ModelSpec._(this.modelFile, this.runId, this.target, this.units, this.backbone, this.weatherOrder, this.weatherMean,
      this.weatherStd, this.classNames);

  factory ModelSpec.fromJson(Map<String, dynamic> j) {
    final weather = (j['inputs'] as List).firstWhere((e) => e['name'] == 'weather') as Map<String, dynamic>;
    final logits = (j['outputs'] as List).firstWhere((e) => e['name'] == 'class_logits') as Map<String, dynamic>;
    List<double> d(List v) => v.map((e) => (e as num).toDouble()).toList();
    final order = (weather['order'] as List).cast<String>();
    if (order.join(',') != 'humidity,temperature,wind_speed') {
      throw FormatException('unexpected weather order $order');
    }
    return ModelSpec._(j['model_file'], j['run_id'], j['target'], j['units'], j['backbone'], order,
        d(weather['mean']), d(weather['std']), (logits['class_names'] as List).cast<String>());
  }

  static ModelSpec readFile(String path) => ModelSpec.fromJson(jsonDecode(File(path).readAsStringSync()));

  /// Raw values by name -> standardised tensor in the model's input order.
  Float32List weatherTensor({required double humidity, required double temperature, required double windSpeed}) {
    final raw = {'humidity': humidity, 'temperature': temperature, 'wind_speed': windSpeed};
    final out = Float32List(3);
    for (var i = 0; i < 3; i++) {
      out[i] = (raw[weatherOrder[i]]! - weatherMean[i]) / weatherStd[i];
    }
    return out;
  }
}
