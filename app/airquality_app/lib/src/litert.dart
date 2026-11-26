// dart:ffi binding of libaq_litert.so (app/native/aq_litert.c): one LiteRT CompiledModel per AqModel.
import 'dart:ffi';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

typedef _InitC = Int32 Function(Pointer<Utf8>);
typedef _InitD = int Function(Pointer<Utf8>);
typedef _LoadC = Pointer<Void> Function(Pointer<Utf8>);
typedef _LoadD = Pointer<Void> Function(Pointer<Utf8>);
typedef _RunC = Int32 Function(Pointer<Void>, Pointer<Float>, Pointer<Float>, Pointer<Float>, Pointer<Float>, Int32);
typedef _RunD = int Function(Pointer<Void>, Pointer<Float>, Pointer<Float>, Pointer<Float>, Pointer<Float>, int);
typedef _HandleIntC = Int32 Function(Pointer<Void>);
typedef _HandleIntD = int Function(Pointer<Void>);
typedef _FreeC = Void Function(Pointer<Void>);
typedef _FreeD = void Function(Pointer<Void>);
typedef _ErrC = Pointer<Utf8> Function();

class LiteRtError implements Exception {
  final String message;
  LiteRtError(this.message);
  @override
  String toString() => 'LiteRtError: $message';
}

class _Lib {
  static final DynamicLibrary lib = DynamicLibrary.open('libaq_litert.so');
  static final init = lib.lookupFunction<_InitC, _InitD>('aq_init');
  static final load = lib.lookupFunction<_LoadC, _LoadD>('aq_load');
  static final run = lib.lookupFunction<_RunC, _RunD>('aq_run');
  static final free = lib.lookupFunction<_FreeC, _FreeD>('aq_free');
  static final nClasses = lib.lookupFunction<_HandleIntC, _HandleIntD>('aq_num_classes');
  static final lastError = lib.lookupFunction<_ErrC, _ErrC>('aq_last_error');
  static String err() => lastError().toDartString();
}

/// Call once with the app's native library directory before loading models.
void litertInit(String nativeLibraryDir) {
  final p = nativeLibraryDir.toNativeUtf8();
  try {
    if (_Lib.init(p) != 0) throw LiteRtError('init: ${_Lib.err()}');
  } finally {
    malloc.free(p);
  }
}

class Prediction {
  final double value;
  final Float32List logits;
  Prediction(this.value, this.logits);
  int get classIndex {
    var best = 0;
    for (var i = 1; i < logits.length; i++) {
      if (logits[i] > logits[best]) best = i;
    }
    return best;
  }
}

/// One compiled model. Native input/output buffers are allocated once and reused for every run.
class AqModel {
  final Pointer<Void> _h;
  final int numClasses;
  final Pointer<Float> _img = malloc<Float>(3 * 224 * 224);
  final Pointer<Float> _w = malloc<Float>(3);
  final Pointer<Float> _v = malloc<Float>(1);
  final Pointer<Float> _logits;
  bool _closed = false;

  AqModel._(this._h, this.numClasses) : _logits = malloc<Float>(numClasses);

  /// Loads and compiles [path] for LiteRT's CPU path.
  static AqModel load(String path) {
    final p = path.toNativeUtf8();
    try {
      final h = _Lib.load(p);
      if (h == nullptr) throw LiteRtError('load ($path): ${_Lib.err()}');
      return AqModel._(h, _Lib.nClasses(h));
    } finally {
      malloc.free(p);
    }
  }

  Prediction run(Float32List image, Float32List weather) {
    if (_closed) throw LiteRtError('model closed');
    if (image.length != 3 * 224 * 224 || weather.length != 3) {
      throw LiteRtError('bad input sizes ${image.length}, ${weather.length}');
    }
    _img.asTypedList(image.length).setAll(0, image);
    _w.asTypedList(3).setAll(0, weather);
    if (_Lib.run(_h, _img, _w, _v, _logits, numClasses) != 0) throw LiteRtError('run: ${_Lib.err()}');
    return Prediction(_v.value, Float32List.fromList(_logits.asTypedList(numClasses)));
  }

  void close() {
    if (_closed) return;
    _closed = true;
    _Lib.free(_h);
    for (final p in [_img, _w, _v, _logits]) {
      malloc.free(p);
    }
  }
}
