import 'dart:io';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import 'services/classifier.dart';

void main() {
  runApp(const CropDiseaseApp());
}

class CropDiseaseApp extends StatelessWidget {
  const CropDiseaseApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Crop Disease Detection',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xFF2F6F4E)),
        useMaterial3: true,
      ),
      home: const DetectionScreen(),
    );
  }
}

class DetectionScreen extends StatefulWidget {
  const DetectionScreen({super.key});

  @override
  State<DetectionScreen> createState() => _DetectionScreenState();
}

class _DetectionScreenState extends State<DetectionScreen> {
  final ImagePicker _picker = ImagePicker();
  final LeafClassifier _classifier = LeafClassifier();

  File? _image;
  bool _loadingModel = true;
  bool _predicting = false;
  String? _error;
  List<LeafPrediction> _predictions = const [];

  @override
  void initState() {
    super.initState();
    _loadModel();
  }

  Future<void> _loadModel() async {
    try {
      await _classifier.load();
    } catch (error) {
      _error = error.toString();
    } finally {
      if (mounted) {
        setState(() => _loadingModel = false);
      }
    }
  }

  Future<void> _pickImage(ImageSource source) async {
    final XFile? picked = await _picker.pickImage(source: source, imageQuality: 92);
    if (picked == null) return;
    setState(() {
      _image = File(picked.path);
      _predictions = const [];
      _error = null;
    });
  }

  Future<void> _predict() async {
    final image = _image;
    if (image == null || _loadingModel) return;
    setState(() => _predicting = true);
    try {
      final predictions = await _classifier.predict(image, topK: 5);
      setState(() => _predictions = predictions);
    } catch (error) {
      setState(() => _error = error.toString());
    } finally {
      if (mounted) {
        setState(() => _predicting = false);
      }
    }
  }

  @override
  void dispose() {
    _classifier.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Scaffold(
      appBar: AppBar(
        title: const Text('Crop Disease Detection'),
        centerTitle: false,
      ),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.all(16),
          children: [
            AspectRatio(
              aspectRatio: 4 / 3,
              child: DecoratedBox(
                decoration: BoxDecoration(
                  borderRadius: BorderRadius.circular(8),
                  color: theme.colorScheme.surfaceContainerHighest,
                ),
                child: _image == null
                    ? const Center(child: Text('No image selected'))
                    : ClipRRect(
                        borderRadius: BorderRadius.circular(8),
                        child: Image.file(_image!, fit: BoxFit.cover),
                      ),
              ),
            ),
            const SizedBox(height: 12),
            Row(
              children: [
                Expanded(
                  child: FilledButton.icon(
                    onPressed: () => _pickImage(ImageSource.camera),
                    icon: const Icon(Icons.photo_camera_outlined),
                    label: const Text('Camera'),
                  ),
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: OutlinedButton.icon(
                    onPressed: () => _pickImage(ImageSource.gallery),
                    icon: const Icon(Icons.photo_library_outlined),
                    label: const Text('Gallery'),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 8),
            FilledButton.icon(
              onPressed: _image == null || _loadingModel || _predicting ? null : _predict,
              icon: _predicting
                  ? const SizedBox.square(
                      dimension: 18,
                      child: CircularProgressIndicator(strokeWidth: 2),
                    )
                  : const Icon(Icons.search),
              label: Text(_loadingModel ? 'Loading Model' : 'Analyze'),
            ),
            if (_error != null) ...[
              const SizedBox(height: 12),
              Text(_error!, style: TextStyle(color: theme.colorScheme.error)),
            ],
            const SizedBox(height: 18),
            Text('Prediction', style: theme.textTheme.titleLarge),
            const SizedBox(height: 8),
            if (_predictions.isEmpty)
              Text('Waiting for a result', style: theme.textTheme.bodyMedium)
            else
              ..._predictions.map((prediction) => PredictionTile(prediction: prediction)),
          ],
        ),
      ),
    );
  }
}

class PredictionTile extends StatelessWidget {
  const PredictionTile({super.key, required this.prediction});

  final LeafPrediction prediction;

  @override
  Widget build(BuildContext context) {
    final confidence = (prediction.confidence * 100).round();
    return Card(
      margin: const EdgeInsets.only(bottom: 8),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(8)),
      child: ListTile(
        title: Text(prediction.disease),
        subtitle: Text('${prediction.crop} - ${prediction.labelId}'),
        trailing: Text('$confidence%'),
      ),
    );
  }
}
