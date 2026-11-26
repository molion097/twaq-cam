// AirQuality: on-device PM2.5 / PM10 / AQI estimation from station camera frames with LiteRT (CPU).
// Measurement jobs are started over adb with intent extras (see lib/src/batch.dart); the home screen lists the
// models found on the device. Every launch writes a boot line to results/gate.log (one line per launch).
import 'dart:io';
import 'dart:isolate';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:path_provider/path_provider.dart';

import 'src/batch.dart';

const _channel = MethodChannel('aq/native');

void main() => runApp(const AirQualityApp());

/// Runs a job in a background isolate. Top-level and non-async on purpose: a closure created inside an async State
/// method also captures that method's state (an _AsyncCompleter, widgets), which cannot be sent to an isolate
/// ("object is unsendable"). Here the closure captures only these four plain values.
Future<String> runJobInIsolate(Map<String, String> extras, String files, String nativeDir, String device) {
  final ex = Map<String, String>.of(extras);
  final token = RootIsolateToken.instance!;  // sendable; lets the isolate call the native JPEG decoder
  return Isolate.run(() => runJob(ex, JobContext(files, nativeDir, device), token: token));
}

class AirQualityApp extends StatelessWidget {
  const AirQualityApp({super.key});
  @override
  Widget build(BuildContext context) => MaterialApp(
        title: 'AirQuality',
        theme: ThemeData(colorSchemeSeed: Colors.teal, useMaterial3: true),
        home: const HomePage(),
      );
}

class HomePage extends StatefulWidget {
  const HomePage({super.key});
  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  final _log = <String>[];
  List<String> _models = [];
  bool _busy = false;

  void _say(String s) => setState(() => _log.insert(0, s));

  @override
  void initState() {
    super.initState();
    _start();
  }

  Future<void> _start() async {
    final files = (await getExternalStorageDirectory())!.path;  // /sdcard/Android/data/<package>/files
    final nativeDir = await _channel.invokeMethod<String>('nativeLibraryDir') ?? '';
    final device = await _channel.invokeMethod<String>('deviceInfo') ?? '?';
    final extras = Map<String, String>.from(await _channel.invokeMethod<Map>('launchExtras') ?? {});
    gateLog(files, 'boot\tdevice=$device');
    final modelDir = Directory('$files/models');
    setState(() => _models = modelDir.existsSync()
        ? (modelDir.listSync().map((e) => e.path.split('/').last).where((n) => n.endsWith('.json')).toList()..sort())
        : []);
    _say('device: $device');
    _say('files: $files');
    if (extras.containsKey('mode')) {
      setState(() => _busy = true);
      _say('job: $extras');
      try {
        // load and run on one background thread (an isolate), so the UI stays responsive
        final summary = await runJobInIsolate(extras, files, nativeDir, device);
        _say('done: $summary');
      } catch (e) {
        _say('error: $e');
      } finally {
        setState(() => _busy = false);
      }
    }
  }

  @override
  Widget build(BuildContext context) => Scaffold(
        appBar: AppBar(title: const Text('AirQuality (LiteRT)')),
        body: Padding(
          padding: const EdgeInsets.all(16),
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Text('Models on device: ${_models.isEmpty ? 'none' : _models.join(', ')}'),
            const SizedBox(height: 8),
            if (_busy) const LinearProgressIndicator(),
            const SizedBox(height: 8),
            Expanded(
              child: ListView(children: [for (final l in _log) Text(l, style: const TextStyle(fontFamily: 'monospace'))]),
            ),
          ]),
        ),
      );
}
