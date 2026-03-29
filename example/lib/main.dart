import 'dart:io';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:photo_validation_and_enhancement/photo_validation_and_enhancement.dart';

void main() {
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Photo Validation Demo',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.blue),
        useMaterial3: true,
      ),
      home: const PhotoScreen(),
    );
  }
}

class PhotoScreen extends StatefulWidget {
  const PhotoScreen({super.key});

  @override
  State<PhotoScreen> createState() => _PhotoScreenState();
}

class _PhotoScreenState extends State<PhotoScreen> {
  File? _originalImage;
  File? _processedImage;
  String? _status;
  bool _isLoading = false;

  final _picker = ImagePicker();
  final _qualityGate = ImageQualityGateService();
  final _bgRemoval = BackgroundRemovalService();

  Future<void> _pickAndProcess() async {
    final XFile? photo = await _picker.pickImage(source: ImageSource.camera);
    if (photo == null) return;

    setState(() {
      _originalImage = File(photo.path);
      _processedImage = null;
      _status = 'Validating quality...';
      _isLoading = true;
    });

    try {
      // 1. Validate Quality
      final result = await _qualityGate.validate(_originalImage!);
      
      if (!result.isAccepted) {
        setState(() {
          _status = 'Rejected: ${result.rejectionReason}';
          _isLoading = false;
        });
        return;
      }

      setState(() {
        _status = 'Quality passed! Removing background...';
      });

      // 2. Process (Background Removal)
      final processed = await _bgRemoval.removeBackground(_originalImage!);

      setState(() {
        _processedImage = processed;
        _status = 'Success!';
        _isLoading = false;
      });
    } catch (e) {
      setState(() {
        _status = 'Error: $e';
        _isLoading = false;
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Photo Validation & Enhancement')),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(16),
        child: Column(
          children: [
            if (_status != null) ...[
              Text(_status!, style: const TextStyle(fontWeight: FontWeight.bold)),
              const SizedBox(height: 20),
            ],
            if (_isLoading) const CircularProgressIndicator(),
            if (_originalImage != null) ...[
              const Text('Original:'),
              Image.file(_originalImage!, height: 200),
              const SizedBox(height: 20),
            ],
            if (_processedImage != null) ...[
              const Text('Processed (White BG):'),
              Image.file(_processedImage!, height: 200),
              const SizedBox(height: 20),
            ],
            ElevatedButton(
              onPressed: _isLoading ? null : _pickAndProcess,
              child: const Text('Capture & Process'),
            ),
          ],
        ),
      ),
    );
  }
}
