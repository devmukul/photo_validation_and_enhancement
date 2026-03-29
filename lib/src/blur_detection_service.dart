// Smart Blur Detection Service
import 'dart:io';
import 'dart:ui';

import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:image/image.dart' as img;

import 'models/face_analysis.dart';

class BlurDetectionService {
  // Thresholds are on the 0-1 luminance scale (ML Kit pixel.luminance is normalised 0–1,
  // so Laplacian values are also in the 0–4 range; typical sharp-face average ≈ 0.05–0.30).
  static const double FACE_BLUR_THRESHOLD = 0.08;
  static const double CRITICAL_BLUR_THRESHOLD = 0.05;

  Future<bool> isFaceBlurry(File imageFile, FaceAnalysis faceAnalysis) async {
    try {
      // Skip blur detection for dummy faces (no-face case)
      if (_isDummyFace(faceAnalysis.face)) {
        return false;
      }

      final image = img.decodeImage(await imageFile.readAsBytes());
      if (image == null) return false;

      // Only check blur if we have a clear face analysis
      if (!faceAnalysis.eyesVisible || !faceAnalysis.isGoodSize) {
        return false; // Can't reliably check blur
      }

      final grayImage = img.grayscale(img.Image.from(image));

      // OPTIMIZED: Check critical regions first (eyes/mouth) - if blurry, early exit
      // This saves ~50% time when face is clearly blurry
      final criticalBlurScore = await _calculateCriticalRegionBlurScore(
        grayImage,
        faceAnalysis.face,
      );

      // Early exit if critical regions are definitely blurry
      if (criticalBlurScore < CRITICAL_BLUR_THRESHOLD) {
        return true; // Face is blurry, no need to check full face
      }

      // Only check full face blur if critical regions passed
      final double blurScore = await _calculateFaceBlurScore(
        grayImage,
        faceAnalysis.face,
      );

      return blurScore < FACE_BLUR_THRESHOLD;
    } catch (e) {
      return false; // Don't block on error
    }
  }

  bool _isDummyFace(Face face) {
    // Check if this is a dummy face (from no-face case)
    return face.boundingBox.left == 0.3 &&
        face.boundingBox.top == 0.3 &&
        face.boundingBox.width == 0.4 &&
        face.boundingBox.height == 0.4;
  }

  Future<double> _calculateFaceBlurScore(img.Image grayImage, Face face) async {
    final rect = face.boundingBox;

    // face.boundingBox is already in absolute pixel coordinates from ML Kit.
    // Do NOT multiply by image dimensions again.
    final startX = rect.left.toInt().clamp(0, grayImage.width - 1);
    final startY = rect.top.toInt().clamp(0, grayImage.height - 1);
    final endX   = rect.right.toInt().clamp(0, grayImage.width - 1);
    final endY   = rect.bottom.toInt().clamp(0, grayImage.height - 1);

    // Ensure we have a valid region to sample
    if (startX >= endX || startY >= endY) {
      return FACE_BLUR_THRESHOLD + 1; // Can't sample — treat as not blurry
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
    // Focus on eyes and mouth area (critical for recognition)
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

    // face.boundingBox is already in absolute pixel coordinates — use directly.
    final faceLeft   = rect.left;
    final faceTop    = rect.top;
    final faceWidth  = rect.width;
    final faceHeight = rect.height;

    // Left eye region
    regions.add(
      Rect.fromLTWH(
        faceLeft + faceWidth * 0.2,
        faceTop + faceHeight * 0.3,
        faceWidth * 0.15,
        faceHeight * 0.1,
      ),
    );

    // Right eye region
    regions.add(
      Rect.fromLTWH(
        faceLeft + faceWidth * 0.65,
        faceTop + faceHeight * 0.3,
        faceWidth * 0.15,
        faceHeight * 0.1,
      ),
    );

    // Mouth region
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

    // 3x3 Laplacian kernel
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

// class BlurDetectionService {
//   static const double FACE_BLUR_THRESHOLD = 6.0;
//   static const double CRITICAL_BLUR_THRESHOLD = 4.0;
//
//   Future<bool> isFaceBlurry(File imageFile, FaceAnalysis faceAnalysis) async {
//     try {
//       // Skip blur detection for dummy faces (no-face case)
//       if (_isDummyFace(faceAnalysis.face)) {
//         return false;
//       }
//
//       final image = img.decodeImage(await imageFile.readAsBytes());
//       if (image == null) return false;
//
//       // Only check blur if we have a clear face analysis
//       if (!faceAnalysis.eyesVisible || !faceAnalysis.isGoodSize) {
//         return false; // Can't reliably check blur
//       }
//
//       final grayImage = img.grayscale(img.Image.from(image));
//       final double blurScore = await _calculateFaceBlurScore(
//           grayImage,
//           faceAnalysis.face
//       );
//       // Use stricter threshold for critical regions
//       final criticalBlurScore = await _calculateCriticalRegionBlurScore(
//           grayImage,
//           faceAnalysis.face
//       );
//
//       final isBlurry = blurScore < FACE_BLUR_THRESHOLD ||
//           criticalBlurScore < CRITICAL_BLUR_THRESHOLD;
//       return isBlurry;
//
//     } catch (e) {
//       return false; // Don't block on error
//     }
//   }
//
//   bool _isDummyFace(Face face) {
//     // Check if this is a dummy face (from no-face case)
//     return face.boundingBox.left == 0.3 &&
//         face.boundingBox.top == 0.3 &&
//         face.boundingBox.width == 0.4 &&
//         face.boundingBox.height == 0.4;
//   }
//
//   Future<double> _calculateFaceBlurScore(img.Image grayImage, Face face) async {
//     final rect = face.boundingBox;
//
//     // Convert normalized coordinates to pixel coordinates
//     final startX = (rect.left * grayImage.width).toInt();
//     final startY = (rect.top * grayImage.height).toInt();
//     final endX = (rect.right * grayImage.width).toInt().clamp(0, grayImage.width - 1);
//     final endY = (rect.bottom * grayImage.height).toInt().clamp(0, grayImage.height - 1);
//
//     // Ensure we have a valid region to sample
//     if (startX >= endX || startY >= endY) {
//       return FACE_BLUR_THRESHOLD + 1; // Not blurry if we can't sample
//     }
//
//     double totalBlur = 0;
//     int sampleCount = 0;
//
//     for (int y = startY; y < endY; y += 2) {
//       for (int x = startX; x < endX; x += 2) {
//         if (_isWithinImage(grayImage, x, y)) {
//           totalBlur += _calculateLaplacianVariance(grayImage, x, y);
//           sampleCount++;
//         }
//       }
//     }
//
//     return sampleCount > 10 ? totalBlur / sampleCount : FACE_BLUR_THRESHOLD + 1;
//   }
//
//   Future<double> _calculateCriticalRegionBlurScore(
//       img.Image grayImage,
//       Face face
//       ) async {
//     // Focus on eyes and mouth area (critical for recognition)
//     final criticalRegions = _getCriticalFaceRegions(face, grayImage.width, grayImage.height);
//     double totalBlur = 0;
//     int sampleCount = 0;
//
//     for (final region in criticalRegions) {
//       final startX = region.left.toInt().clamp(0, grayImage.width - 1);
//       final startY = region.top.toInt().clamp(0, grayImage.height - 1);
//       final endX = region.right.toInt().clamp(0, grayImage.width - 1);
//       final endY = region.bottom.toInt().clamp(0, grayImage.height - 1);
//
//       for (int y = startY; y < endY; y += 1) {
//         for (int x = startX; x < endX; x += 1) {
//           if (_isWithinImage(grayImage, x, y)) {
//             totalBlur += _calculateLaplacianVariance(grayImage, x, y);
//             sampleCount++;
//           }
//         }
//       }
//     }
//
//     return sampleCount > 5 ? totalBlur / sampleCount : CRITICAL_BLUR_THRESHOLD + 1;
//   }
//
//   List<Rect> _getCriticalFaceRegions(Face face, int imageWidth, int imageHeight) {
//     final rect = face.boundingBox;
//     final regions = <Rect>[];
//
//     // Convert normalized coordinates to pixel coordinates
//     final faceLeft = rect.left * imageWidth;
//     final faceTop = rect.top * imageHeight;
//     final faceWidth = rect.width * imageWidth;
//     final faceHeight = rect.height * imageHeight;
//
//     // Left eye region
//     regions.add(Rect.fromLTWH(
//       faceLeft + faceWidth * 0.2,
//       faceTop + faceHeight * 0.3,
//       faceWidth * 0.15,
//       faceHeight * 0.1,
//     ));
//
//     // Right eye region
//     regions.add(Rect.fromLTWH(
//       faceLeft + faceWidth * 0.65,
//       faceTop + faceHeight * 0.3,
//       faceWidth * 0.15,
//       faceHeight * 0.1,
//     ));
//
//     // Mouth region
//     regions.add(Rect.fromLTWH(
//       faceLeft + faceWidth * 0.3,
//       faceTop + faceHeight * 0.6,
//       faceWidth * 0.4,
//       faceHeight * 0.15,
//     ));
//
//     return regions;
//   }
//
//   double _calculateLaplacianVariance(img.Image grayImage, int x, int y) {
//     if (!_isWithinImage(grayImage, x, y, 1)) return 0;
//
//     // 3x3 Laplacian kernel
//     final kernel = [
//       [0, -1, 0],
//       [-1, 4, -1],
//       [0, -1, 0]
//     ];
//
//     double laplacian = 0;
//     for (int ky = -1; ky <= 1; ky++) {
//       for (int kx = -1; kx <= 1; kx++) {
//         final pixel = grayImage.getPixel(x + kx, y + ky).luminance;
//         laplacian += pixel * kernel[ky + 1][kx + 1];
//       }
//     }
//
//     return laplacian.abs().toDouble();
//   }
//
//   bool _isWithinImage(img.Image image, int x, int y, [int border = 0]) {
//     return x >= border &&
//         x < image.width - border &&
//         y >= border &&
//         y < image.height - border;
//   }
// }
