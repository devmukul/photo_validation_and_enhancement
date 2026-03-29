import 'dart:io';
import 'dart:ui';
import 'package:flutter/foundation.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:image/image.dart' as img;
import 'models/face_analysis.dart';

/// Service for detecting if a face is covered by objects like masks, hands, or dark glasses.
class CoveredFaceDetectionService {
  /// Analyzes the [imageFile] to detect if the [faceAnalysis] suggests a covered face.
  ///
  /// Uses pixel luminance analysis in key facial regions (nose, mouth, eyes) 
  /// to identify anomalies consistent with face coverings.
  Future<bool> isFaceCovered(File imageFile, FaceAnalysis faceAnalysis) async {
    try {
      final imageBytes = await imageFile.readAsBytes();
      final img.Image? originalImage = img.decodeImage(imageBytes);
      if (originalImage == null) return false;

      final Face face = faceAnalysis.face;
      final Rect boundingBox = face.boundingBox;

      // Check mouth/nose area for mask/hand
      final mouthRegion = _getMouthRegion(boundingBox, originalImage.width, originalImage.height);
      final double mouthLuminance = _calculateRegionLuminance(originalImage, mouthRegion);

      // Check eye regions for dark glasses
      final leftEyeRegion = _getEyeRegion(face, FaceLandmarkType.leftEye, originalImage.width, originalImage.height);
      final rightEyeRegion = _getEyeRegion(face, FaceLandmarkType.rightEye, originalImage.width, originalImage.height);

      final double leftEyeLuminance = _calculateRegionLuminance(originalImage, leftEyeRegion);
      final double rightEyeLuminance = _calculateRegionLuminance(originalImage, rightEyeRegion);

      // Heuristic: Significant luminance difference or extremely low luminance in ocular/oral regions
      if (mouthLuminance < 40 || (leftEyeLuminance < 30 && rightEyeLuminance < 30)) {
        return true;
      }

      return false;
    } catch (e) {
      debugPrint("Error in covered face detection: $e");
      return false;
    }
  }

  double _calculateRegionLuminance(img.Image image, Rect region) {
    if (region.isEmpty) return 128.0;

    double totalLuminance = 0;
    int count = 0;

    for (int y = region.top.toInt(); y < region.bottom.toInt(); y++) {
      for (int x = region.left.toInt(); x < region.right.toInt(); x++) {
        if (x >= 0 && x < image.width && y >= 0 && y < image.height) {
          final pixel = image.getPixel(x, y);
          totalLuminance += pixel.luminance;
          count++;
        }
      }
    }

    return count > 0 ? totalLuminance / count : 128.0;
  }

  Rect _getMouthRegion(Rect faceBox, int width, int height) {
    return Rect.fromLTWH(
      faceBox.left + faceBox.width * 0.25,
      faceBox.top + faceBox.height * 0.6,
      faceBox.width * 0.5,
      faceBox.height * 0.3,
    );
  }

  Rect _getEyeRegion(Face face, FaceLandmarkType type, int width, int height) {
    final landmark = face.landmarks[type];
    if (landmark == null) {
      final faceBox = face.boundingBox;
      final isLeft = type == FaceLandmarkType.leftEye;
      return Rect.fromLTWH(
        faceBox.left + (isLeft ? faceBox.width * 0.2 : faceBox.width * 0.6),
        faceBox.top + faceBox.height * 0.3,
        faceBox.width * 0.2,
        faceBox.height * 0.15,
      );
    }
    return Rect.fromCenter(
      center: Offset(landmark.position.x.toDouble(), landmark.position.y.toDouble()),
      width: face.boundingBox.width * 0.2,
      height: face.boundingBox.height * 0.15,
    );
  }
}
