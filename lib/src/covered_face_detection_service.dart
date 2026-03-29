import 'dart:io';

import 'package:flutter/material.dart';
import 'package:google_mlkit_selfie_segmentation/google_mlkit_selfie_segmentation.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';

import 'models/face_analysis.dart';

class CoveredFaceDetectionService {
  static const double coverageThreshold = 0.3;
  static const int minCoveredPoints = 2;
  static const int totalSamplePoints = 7;

  Future<bool> isFaceCovered(File imageFile, FaceAnalysis faceAnalysis) async {
    if (_isDummyFace(faceAnalysis.face)) {
      return false;
    }

    if (!faceAnalysis.eyesVisible || !faceAnalysis.isGoodSize) {
      return false;
    }

    final segmenter = SelfieSegmenter(mode: SegmenterMode.single);

    try {
      final inputImage = InputImage.fromFile(imageFile);
      final segmentedMask = await segmenter.processImage(inputImage);

      if (segmentedMask == null) {
        return false;
      }

      final confidences = segmentedMask.confidences;
      final maskWidth = segmentedMask.width;
      final maskHeight = segmentedMask.height;

      final faceRect = faceAnalysis.face.boundingBox;

      final samplePoints = _getHijabFriendlyFacePoints(faceRect);

      assert(
      samplePoints.length == totalSamplePoints,
      'totalSamplePoints must match samplePoints.length',
      );

      int lowConfidenceCount = 0;

      for (final point in samplePoints) {
        final int maskX = point.dx.round().clamp(0, maskWidth - 1);
        final int maskY = point.dy.round().clamp(0, maskHeight - 1);
        final int confidenceIndex = maskY * maskWidth + maskX;

        if (confidenceIndex < confidences.length && confidenceIndex >= 0) {
          final confidence = confidences[confidenceIndex];
          if (confidence < coverageThreshold) {
            lowConfidenceCount++;
          }
        }
      }

      final coveragePercentage =
          (lowConfidenceCount / totalSamplePoints) * 100.0;
      final bool hijabFriendlyCovered = lowConfidenceCount >= minCoveredPoints;

      final bool foreignOcclusion = _hasForegroundObjectOcclusion(
        confidences,
        maskWidth,
        maskHeight,
        faceRect,
      );

      print(
        "Face coverage (hijab-friendly): "
            "$lowConfidenceCount/$totalSamplePoints "
            "(${coveragePercentage.toStringAsFixed(1)}%), "
            "hijabCovered=$hijabFriendlyCovered, "
            "foreignOcclusion=$foreignOcclusion",
      );

      return hijabFriendlyCovered || foreignOcclusion;
    } catch (e) {
      print("Face coverage detection error: $e");
      return false;
    } finally {
      await segmenter.close();
    }
  }

  bool _hasForegroundObjectOcclusion(
      List<double> confidences,
      int maskWidth,
      int maskHeight,
      Rect faceRect,
      ) {
    // Slightly stricter threshold for occlusion detection
    const double occlusionThreshold = 0.5;

    // ---------- Central vertical band (center of face) ----------
    const int verticalSamples = 18;

    // From below eyes to chin/lower face
    final double topY = faceRect.top + faceRect.height * 0.35;
    final double bottomY = faceRect.top + faceRect.height * 0.80;

    int verticalLow = 0;
    int verticalTotal = 0;

    // Three close columns around the center line of the face (x fractions)
    const List<double> centralXs = [0.45, 0.50, 0.55];

    for (int i = 0; i < verticalSamples; i++) {
      final double t = verticalSamples == 1 ? 0.0 : i / (verticalSamples - 1);
      final double y = topY + (bottomY - topY) * t;

      for (final fx in centralXs) {
        final double x = faceRect.left + faceRect.width * fx;

        final int ix = x.round().clamp(0, maskWidth - 1);
        final int iy = y.round().clamp(0, maskHeight - 1);
        final int idx = iy * maskWidth + ix;

        if (idx < 0 || idx >= confidences.length) continue;

        verticalTotal++;
        if (confidences[idx] < occlusionThreshold) {
          verticalLow++;
        }
      }
    }

    final double verticalRatio = verticalTotal == 0
        ? 0.0
        : verticalLow / verticalTotal;

    // ---------- Horizontal line across the mouth ----------
    final double mouthY = faceRect.top + faceRect.height * 0.65;
    const List<double> mouthXs = [0.30, 0.40, 0.50, 0.60, 0.70];

    int mouthLow = 0;
    int mouthTotal = 0;

    for (final fx in mouthXs) {
      final double x = faceRect.left + faceRect.width * fx;

      final int ix = x.round().clamp(0, maskWidth - 1);
      final int iy = mouthY.round().clamp(0, maskHeight - 1);
      final int idx = iy * maskWidth + ix;

      if (idx < 0 || idx >= confidences.length) continue;

      mouthTotal++;
      if (confidences[idx] < occlusionThreshold) {
        mouthLow++;
      }
    }

    final double mouthRatio = mouthTotal == 0 ? 0.0 : mouthLow / mouthTotal;

    // If a significant part of the central band OR mouth line
    // is non-person, we assume an occluding object is present.
    const double ratioThreshold = 0.3; // 30% of samples

    final bool centralBlocked = verticalRatio >= ratioThreshold;
    final bool mouthBlocked = mouthRatio >= ratioThreshold;

    return centralBlocked || mouthBlocked;
  }

  List<Offset> _getHijabFriendlyFacePoints(Rect faceRect) {
    return [
      // Focus on critical visible areas (excluding forehead for hijab)

      // Eye areas - MUST be visible
      Offset(
        faceRect.left + faceRect.width * 0.4,
        faceRect.top + faceRect.height * 0.35,
      ), // Left eye area
      Offset(
        faceRect.left + faceRect.width * 0.6,
        faceRect.top + faceRect.height * 0.35,
      ), // Right eye area
      // Cheek areas
      Offset(
        faceRect.left + faceRect.width * 0.3,
        faceRect.top + faceRect.height * 0.5,
      ), // Left cheek
      Offset(
        faceRect.left + faceRect.width * 0.7,
        faceRect.top + faceRect.height * 0.5,
      ), // Right cheek
      // Nose area - MUST be visible
      Offset(
        faceRect.left + faceRect.width * 0.5,
        faceRect.top + faceRect.height * 0.5,
      ), // Nose bridge
      // Mouth area - MUST be visible
      Offset(
        faceRect.left + faceRect.width * 0.5,
        faceRect.top + faceRect.height * 0.65,
      ), // Upper lip
      Offset(
        faceRect.left + faceRect.width * 0.5,
        faceRect.top + faceRect.height * 0.75,
      ), // Chin/lower face
    ];
  }

  bool _isDummyFace(Face face) {
    // Check if this is a dummy face (from no-face case)
    return face.boundingBox.left == 0.3 &&
        face.boundingBox.top == 0.3 &&
        face.boundingBox.width == 0.4 &&
        face.boundingBox.height == 0.4;
  }

  // Optional: Get detailed coverage information for the original 7-point rule.
  Map<String, dynamic> getCoverageAnalysis(int lowConfidenceCount) {
    final coveragePercent = (lowConfidenceCount / totalSamplePoints) * 100;
    return {
      'isCovered': lowConfidenceCount >= minCoveredPoints,
      'coveredPoints': lowConfidenceCount,
      'totalPoints': totalSamplePoints,
      'coveragePercent': coveragePercent,
      'severity': coveragePercent > 50
          ? 'high'
          : coveragePercent > 25
          ? 'medium'
          : 'low',
    };
  }
}

// class CoveredFaceDetectionService {
//   static const double coverageThreshold = 0.3;
//   static const int minCoveredPoints = 2;
//   static const int totalSamplePoints = 7;
//
//   Future<bool> isFaceCovered(File imageFile, FaceAnalysis faceAnalysis) async {
//     if (_isDummyFace(faceAnalysis.face)) {
//       return false;
//     }
//
//     if (!faceAnalysis.eyesVisible || !faceAnalysis.isGoodSize) {
//       return false;
//     }
//
//     final segmenter = SelfieSegmenter(mode: SegmenterMode.single);
//
//     try {
//       final inputImage = InputImage.fromFile(imageFile);
//       final segmentedMask = await segmenter.processImage(inputImage);
//
//       if (segmentedMask == null) {
//         return false;
//       }
//
//       final confidences = segmentedMask.confidences;
//       final maskWidth = segmentedMask.width;
//       final maskHeight = segmentedMask.height;
//
//       final faceRect = faceAnalysis.face.boundingBox;
//
//       final samplePoints = _getHijabFriendlyFacePoints(faceRect);
//
//       assert(
//         samplePoints.length == totalSamplePoints,
//         'totalSamplePoints must match samplePoints.length',
//       );
//
//       int lowConfidenceCount = 0;
//
//       for (final point in samplePoints) {
//         final int maskX = point.dx.round().clamp(0, maskWidth - 1);
//         final int maskY = point.dy.round().clamp(0, maskHeight - 1);
//         final int confidenceIndex = maskY * maskWidth + maskX;
//
//         if (confidenceIndex < confidences.length && confidenceIndex >= 0) {
//           final confidence = confidences[confidenceIndex];
//           if (confidence < coverageThreshold) {
//             lowConfidenceCount++;
//           }
//         }
//       }
//
//       final coveragePercentage =
//           (lowConfidenceCount / totalSamplePoints) * 100.0;
//       final bool hijabFriendlyCovered = lowConfidenceCount >= minCoveredPoints;
//
//       final bool foreignOcclusion = _hasForegroundObjectOcclusion(
//         confidences,
//         maskWidth,
//         maskHeight,
//         faceRect,
//       );
//
//       debugPrint(
//         "Face coverage (hijab-friendly): "
//         "$lowConfidenceCount/$totalSamplePoints "
//         "(${coveragePercentage.toStringAsFixed(1)}%), "
//         "hijabCovered=$hijabFriendlyCovered, "
//         "foreignOcclusion=$foreignOcclusion",
//       );
//
//       return hijabFriendlyCovered || foreignOcclusion;
//     } catch (e) {
//       debugPrint("Face coverage detection error: $e");
//       return false;
//     } finally {
//       await segmenter.close();
//     }
//   }
//
//   bool _hasForegroundObjectOcclusion(
//     List<double> confidences,
//     int maskWidth,
//     int maskHeight,
//     Rect faceRect,
//   ) {
//     // Slightly stricter threshold for occlusion detection
//     const double occlusionThreshold = 0.5;
//
//     // ---------- Central vertical band (center of face) ----------
//     const int verticalSamples = 18;
//
//     // From below eyes to chin/lower face
//     final double topY = faceRect.top + faceRect.height * 0.35;
//     final double bottomY = faceRect.top + faceRect.height * 0.80;
//
//     int verticalLow = 0;
//     int verticalTotal = 0;
//
//     // Three close columns around the center line of the face (x fractions)
//     const List<double> centralXs = [0.45, 0.50, 0.55];
//
//     for (int i = 0; i < verticalSamples; i++) {
//       final double t = verticalSamples == 1 ? 0.0 : i / (verticalSamples - 1);
//       final double y = topY + (bottomY - topY) * t;
//
//       for (final fx in centralXs) {
//         final double x = faceRect.left + faceRect.width * fx;
//
//         final int ix = x.round().clamp(0, maskWidth - 1);
//         final int iy = y.round().clamp(0, maskHeight - 1);
//         final int idx = iy * maskWidth + ix;
//
//         if (idx < 0 || idx >= confidences.length) continue;
//
//         verticalTotal++;
//         if (confidences[idx] < occlusionThreshold) {
//           verticalLow++;
//         }
//       }
//     }
//
//     final double verticalRatio = verticalTotal == 0
//         ? 0.0
//         : verticalLow / verticalTotal;
//
//     // ---------- Horizontal line across the mouth ----------
//     final double mouthY = faceRect.top + faceRect.height * 0.65;
//     const List<double> mouthXs = [0.30, 0.40, 0.50, 0.60, 0.70];
//
//     int mouthLow = 0;
//     int mouthTotal = 0;
//
//     for (final fx in mouthXs) {
//       final double x = faceRect.left + faceRect.width * fx;
//
//       final int ix = x.round().clamp(0, maskWidth - 1);
//       final int iy = mouthY.round().clamp(0, maskHeight - 1);
//       final int idx = iy * maskWidth + ix;
//
//       if (idx < 0 || idx >= confidences.length) continue;
//
//       mouthTotal++;
//       if (confidences[idx] < occlusionThreshold) {
//         mouthLow++;
//       }
//     }
//
//     final double mouthRatio = mouthTotal == 0 ? 0.0 : mouthLow / mouthTotal;
//
//     // If a significant part of the central band OR mouth line
//     // is non-person, we assume an occluding object is present.
//     const double ratioThreshold = 0.3; // 30% of samples
//
//     final bool centralBlocked = verticalRatio >= ratioThreshold;
//     final bool mouthBlocked = mouthRatio >= ratioThreshold;
//
//     return centralBlocked || mouthBlocked;
//   }
//   List<Offset> _getHijabFriendlyFacePoints(Rect faceRect) {
//     return [
//       // Focus on critical visible areas (excluding forehead for hijab)
//
//       // Eye areas - MUST be visible
//       Offset(
//         faceRect.left + faceRect.width * 0.4,
//         faceRect.top + faceRect.height * 0.35,
//       ), // Left eye area
//       Offset(
//         faceRect.left + faceRect.width * 0.6,
//         faceRect.top + faceRect.height * 0.35,
//       ), // Right eye area
//       // Cheek areas
//       Offset(
//         faceRect.left + faceRect.width * 0.3,
//         faceRect.top + faceRect.height * 0.5,
//       ), // Left cheek
//       Offset(
//         faceRect.left + faceRect.width * 0.7,
//         faceRect.top + faceRect.height * 0.5,
//       ), // Right cheek
//       // Nose area - MUST be visible
//       Offset(
//         faceRect.left + faceRect.width * 0.5,
//         faceRect.top + faceRect.height * 0.5,
//       ), // Nose bridge
//       // Mouth area - MUST be visible
//       Offset(
//         faceRect.left + faceRect.width * 0.5,
//         faceRect.top + faceRect.height * 0.65,
//       ), // Upper lip
//       Offset(
//         faceRect.left + faceRect.width * 0.5,
//         faceRect.top + faceRect.height * 0.75,
//       ), // Chin/lower face
//     ];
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
//   // Optional: Get detailed coverage information for the original 7-point rule.
//   Map<String, dynamic> getCoverageAnalysis(int lowConfidenceCount) {
//     final coveragePercent = (lowConfidenceCount / totalSamplePoints) * 100;
//     return {
//       'isCovered': lowConfidenceCount >= minCoveredPoints,
//       'coveredPoints': lowConfidenceCount,
//       'totalPoints': totalSamplePoints,
//       'coveragePercent': coveragePercent,
//       'severity': coveragePercent > 50
//           ? 'high'
//           : coveragePercent > 25
//           ? 'medium'
//           : 'low',
//     };
//   }
// }
