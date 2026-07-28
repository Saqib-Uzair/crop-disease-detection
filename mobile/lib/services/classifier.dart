import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

class LeafPrediction {
  const LeafPrediction({
    required this.labelId,
    required this.crop,
    required this.disease,
    required this.confidence,
  });

  final String labelId;
  final String crop;
  final String disease;
  final double confidence;
}

class _CropLabel {
  const _CropLabel({
    required this.index,
    required this.id,
    required this.crop,
    required this.disease,
  });

  final int index;
  final String id;
  final String crop;
  final String disease;
}

class LeafClassifier {
  Interpreter? _interpreter;
  List<_CropLabel> _labels = const [];

  // Read from assets/labels.json rather than hardcoded, so retraining at a different
  // resolution does not silently feed the interpreter the wrong tensor.
  int _imageSize = 224;

  int get imageSize => _imageSize;

  Future<void> load() async {
    final labelsRaw = await rootBundle.loadString('assets/labels.json');
    final labelsPayload = jsonDecode(labelsRaw) as Map<String, dynamic>;

    _labels = (labelsPayload['labels'] as List<dynamic>)
        .map(
          (item) => _CropLabel(
            index: item['index'] as int,
            id: item['id'] as String,
            crop: item['crop'] as String,
            disease: item['disease'] as String,
          ),
        )
        .toList()
      ..sort((a, b) => a.index.compareTo(b.index));

    if (_labels.isEmpty) {
      throw StateError('assets/labels.json contains no labels');
    }

    final size = labelsPayload['image_size'] as List<dynamic>?;
    if (size != null && size.length == 2) {
      if (size[0] != size[1]) {
        throw StateError('Only square inputs are supported, got $size');
      }
      _imageSize = size[0] as int;
    }

    final interpreter = await Interpreter.fromAsset('assets/model.tflite');
    _interpreter = interpreter;

    // Trust the interpreter over the JSON: if the two disagree, every prediction would
    // carry the wrong name, which is worse than refusing to start.
    final inputShape = interpreter.getInputTensor(0).shape;
    final outputShape = interpreter.getOutputTensor(0).shape;

    if (outputShape.last != _labels.length) {
      throw StateError(
        'model.tflite outputs ${outputShape.last} classes but labels.json lists '
        '${_labels.length}. Re-run scripts/export_tflite.py to sync both assets.',
      );
    }
    if (inputShape.length != 4 ||
        inputShape[1] != _imageSize ||
        inputShape[2] != _imageSize ||
        inputShape[3] != 3) {
      throw StateError(
        'model.tflite expects input $inputShape but labels.json declares '
        '${[1, _imageSize, _imageSize, 3]}.',
      );
    }
  }

  Future<List<LeafPrediction>> predict(File file, {int topK = 5}) async {
    final interpreter = _interpreter;
    if (interpreter == null) {
      throw StateError('Model is not loaded');
    }
    if (_labels.isEmpty) {
      throw StateError('Labels are not loaded');
    }

    final input = await _imageToInput(file);
    final output = [List<double>.filled(_labels.length, 0)];
    interpreter.run(input, output);

    final probabilities = _softmaxIfNeeded(output.first);
    final ranked = List<int>.generate(probabilities.length, (index) => index)
      ..sort((a, b) => probabilities[b].compareTo(probabilities[a]));

    return ranked.take(topK).map((index) {
      final label = _labels[index];
      return LeafPrediction(
        labelId: label.id,
        crop: label.crop,
        disease: label.disease,
        confidence: probabilities[index],
      );
    }).toList();
  }

  Future<List<List<List<List<double>>>>> _imageToInput(File file) async {
    final bytes = await file.readAsBytes();
    final decoded = img.decodeImage(bytes);
    if (decoded == null) {
      throw ArgumentError('Selected file is not a readable image');
    }

    // copyResize defaults to Interpolation.nearest, which aliases badly when a
    // multi-megapixel camera photo is reduced to 224px and does not match the
    // antialiased bilinear filter used during training. Interpolation.average performs
    // area averaging, which is the closest equivalent for large downscales.
    final resized = img.copyResize(
      decoded,
      width: _imageSize,
      height: _imageSize,
      interpolation: img.Interpolation.average,
    );

    return [
      List.generate(_imageSize, (y) {
        return List.generate(_imageSize, (x) {
          final pixel = resized.getPixel(x, y);
          return [
            pixel.r.toDouble(),
            pixel.g.toDouble(),
            pixel.b.toDouble(),
          ];
        });
      }),
    ];
  }

  List<double> _softmaxIfNeeded(List<double> values) {
    final sum = values.fold<double>(0, (total, value) => total + value);
    final allPositive = values.every((value) => value >= 0);
    if (allPositive && (sum - 1.0).abs() < 1e-3) {
      return values;
    }
    final maxValue = values.reduce(math.max);
    final expValues = values.map((value) => math.exp(value - maxValue)).toList();
    final expSum = expValues.fold<double>(0, (total, value) => total + value);
    return expValues.map((value) => value / expSum).toList();
  }

  void close() {
    _interpreter?.close();
    _interpreter = null;
  }
}
