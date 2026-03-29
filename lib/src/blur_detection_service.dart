import 'dart:io';
import 'dart:ui';

import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:image/image.dart' as img;

import 'models/face_analysis.dart';

/// Service for detecting motion or focus blur within face regions.
class BlurDetectionService {
  /// Threshold for overall face blur (Laplacian variance).
  static const double FACE_BLUR_THRESHOLD = 0.08;
  
  /// Threshold for critical regions (eyes/mouth).
  static const double CRITICAL_BLUR_THRESHOLD = 0.05;

  /// Analyzes the [imageFile] to determine if the detected [faceAnalysis] is blurry.
  ///
  /// Uses a combination of overall face blur and critical region (eyes/mouth) focus checks.
  Future<bool> isFaceBlurry(File imageFile, FaceAnalysis faceAnalysis) async {
    try {
      if (_isDummyFace(faceAnalysis.face)) {
        return false;
      }

      final image = img.decodeImage(await imageFile.readAsBytes());
      if (image == null) return false;

      if (!faceAnalysis.eyesVisible || !faceAnalysis.isGoodSize) {
        return false; 
      }

      final grayImage = img.grayscale(img.Image.from(image));

      final criticalBlurScore = await _calculateCriticalRegionBlurScore(
        grayImage,
        faceAnalysis.face,
      );

      if (criticalBlurScore < CRITICAL_BLUR_THRESHOLD) {
        return true; 
      }

      final double blurScore = await _calculateFaceBlurScore(
        grayImage,
        faceAnalysis.face,
      );

      return blurScore < FACE_BLUR_THRESHOLD;
    } catch (e) {
      return false; 
    }
  }

  bool _isDummyFace(Face face) {
    return face.boundingBox.left == 0.3 &&
        face.boundingBox.top == 0.3 &&
        face.boundingBox.width == 0.4 &&
        face.boundingBox.height == 0.4;
  }

  Future<double> _calculateFaceBlurScore(img.Image grayImage, Face face) async {
    final rect = face.boundingBox;
    final startX = rect.left.toInt().clamp(0, grayImage.width - 1);
    final startY = rect.top.toInt().clamp(0, grayImage.height - 1);
    final endX   = rect.right.toInt().clamp(0, grayImage.width - 1);
    final endY   = rect.bottom.toInt().clamp(0, grayImage.height - 1);

    if (startX >= endX || startY >= endY) {
      return FACE_BLUR_THRESHOLD + 1;
    }

    double totalBlur = 0;
    int sampleCount = 0;

    for (int y = startY; y < endY; y += 2) {
      for (int x = startX; x < endX; x += 2) {
        if (_isWithinImage(grayImage, x, y)) {
          totalBlur += _calculateLaplacianVariance(grayImage, x, y);
          sampleCount++;
        }
      }
    }

    return sampleCount > 10 ? totalBlur / sampleCount : FACE_BLUR_THRESHOLD + 1;
  }

  Future<double> _calculateCriticalRegionBlurScore(
    img.Image grayImage,
    Face face,
  ) async {
    final criticalRegions = _getCriticalFaceRegions(
      face,
      grayImage.width,
      grayImage.height,
    );
    double totalBlur = 0;
    int sampleCount = 0;

    for (final region in criticalRegions) {
      final startX = region.left.toInt().clamp(0, grayImage.width - 1);
      final startY = region.top.toInt().clamp(0, grayImage.height - 1);
      final endX = region.right.toInt().clamp(0, grayImage.width - 1);
      final endY = region.bottom.toInt().clamp(0, grayImage.height - 1);

      for (int y = startY; y < endY; y += 1) {
        for (int x = startX; x < endX; x += 1) {
          if (_isWithinImage(grayImage, x, y)) {
            totalBlur += _calculateLaplacianVariance(grayImage, x, y);
            sampleCount++;
          }
        }
      }
    }

    return sampleCount > 5
        ? totalBlur / sampleCount
        : CRITICAL_BLUR_THRESHOLD + 1;
  }

  List<Rect> _getCriticalFaceRegions(
    Face face,
    int imageWidth,
    int imageHeight,
  ) {
    final rect = face.boundingBox;
    final regions = <Rect>[];

    final faceLeft   = rect.left;
    final faceTop    = rect.top;
    final faceWidth  = rect.width;
    final faceHeight = rect.height;

    regions.add(
      Rect.fromLTWH(
        faceLeft + faceWidth * 0.2,
        faceTop + faceHeight * 0.3,
        faceWidth * 0.15,
        faceHeight * 0.1,
      ),
    );

    regions.add(
      Rect.fromLTWH(
        faceLeft + faceWidth * 0.65,
        faceTop + faceHeight * 0.3,
        faceWidth * 0.15,
        faceHeight * 0.1,
      ),
    );

    regions.add(
      Rect.fromLTWH(
        faceLeft + faceWidth * 0.3,
        faceTop + faceHeight * 0.6,
        faceWidth * 0.4,
        faceHeight * 0.15,
      ),
    );

    return regions;
  }

  double _calculateLaplacianVariance(img.Image grayImage, int x, int y) {
    if (!_isWithinImage(grayImage, x, y, 1)) return 0;

    final kernel = [
      [0, -1, 0],
      [-1, 4, -1],
      [0, -1, 0],
    ];

    double laplacian = 0;
    for (int ky = -1; ky <= 1; ky++) {
      for (int kx = -1; kx <= 1; kx++) {
        final pixel = grayImage.getPixel(x + kx, y + ky).luminance;
        laplacian += pixel * kernel[ky + 1][kx + 1];
      }
    }

    return laplacian.abs().toDouble();
  }

  bool _isWithinImage(img.Image image, int x, int y, [int border = 0]) {
    return x >= border &&
        x < image.width - border &&
        y >= border &&
        y < image.height - border;
  }
}
