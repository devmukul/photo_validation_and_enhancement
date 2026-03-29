import 'dart:io';
import 'dart:math';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:image/image.dart' as img;
import 'package:path_provider/path_provider.dart';

/// Service for intelligently cropping and re-centering images around a detected face.
class FaceRecenterService {
  /// Detects the face in [imageFile] and re-centers/crops the image for a professional portrait look.
  ///
  /// Returns a new [File] pointing to the cropped image.
  Future<File> recenterFace(File imageFile) async {
    try {
      final faceDetector = FaceDetector(
        options: FaceDetectorOptions(
          performanceMode: FaceDetectorMode.accurate
        ),
      );

      final List<Face> faces = await faceDetector.processImage(
        InputImage.fromFilePath(imageFile.path),
      );

      final img.Image? originalImage = img.decodeImage(await imageFile.readAsBytes());
      if (originalImage == null) return imageFile;

      if (faces.isEmpty) {
        return _fallbackProcess(originalImage);
      }

      final Face face = faces.first;
      return _processAndCropImage(originalImage, face);
    } catch (e) {
      return imageFile;
    }
  }

  Future<File> _processAndCropImage(img.Image originalImage, Face face) async {
    final rect = face.boundingBox;
    
    // Heuristic for portrait crop: 2x face width, 2.5x face height
    final double cropWidth = rect.width * 2.0;
    final double cropHeight = rect.height * 2.5;
    
    final double centerX = rect.left + rect.width / 2;
    final double centerY = rect.top + rect.height * 0.4; // Offset slightly up for forehead

    final int left = (centerX - cropWidth / 2).toInt().clamp(0, originalImage.width);
    final int top = (centerY - cropHeight / 2).toInt().clamp(0, originalImage.height);
    final int width = cropWidth.toInt().clamp(1, originalImage.width - left);
    final int height = cropHeight.toInt().clamp(1, originalImage.height - top);

    final cropped = img.copyCrop(originalImage, x: left, y: top, width: width, height: height);
    
    final tempDir = await getTemporaryDirectory();
    final path = "${tempDir.path}/recentered_${DateTime.now().millisecondsSinceEpoch}.jpg";
    final file = File(path);
    await file.writeAsBytes(img.encodeJpg(cropped));
    
    return file;
  }

  Future<File> _fallbackProcess(img.Image original) async {
    // Simple center crop if no face found
    final size = min(original.width, original.height);
    final cropped = img.copyCrop(
      original, 
      x: (original.width - size) ~/ 2, 
      y: (original.height - size) ~/ 2, 
      width: size, 
      height: size
    );

    final tempDir = await getTemporaryDirectory();
    final path = "${tempDir.path}/fallback_${DateTime.now().millisecondsSinceEpoch}.jpg";
    final file = File(path);
    await file.writeAsBytes(img.encodeJpg(cropped));
    return file;
  }
}
