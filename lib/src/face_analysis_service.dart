import 'dart:io';
import 'dart:math';

import 'package:flutter/material.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';

import 'models/face_analysis.dart';
import 'models/face_analysis_result.dart';

class FaceAnalysisService {
  static const double maxHeadYaw = 25.0;
  static const double maxHeadPitch = 105.0;
  static const double maxHeadRoll = 18.0;
  static const double minFaceSize = 0.15;

  Future<FaceAnalysisResult> analyzeFace(File imageFile) async {
    final faceDetector = FaceDetector(
      options: FaceDetectorOptions(
        enableContours: true,
        enableLandmarks: true,
        enableClassification: true,
        enableTracking: false,
        performanceMode: FaceDetectorMode.accurate,
        minFaceSize: minFaceSize,
      ),
    );

    try {
      final inputImage = InputImage.fromFile(imageFile);
      final faces = await faceDetector.processImage(inputImage);

      if (faces.isEmpty) {
        return FaceAnalysisResult.noFace();
      }

      return _analyzeFaceDetails(faces);
    } catch (e) {
      print("Face analysis error: $e");
      return FaceAnalysisResult.noFace();
    } finally {
      await faceDetector.close();
    }
  }

  FaceAnalysisResult _analyzeFaceDetails(List<Face> faces) {
    final List<FaceAnalysis> faceAnalyses = [];

    for (final face in faces) {
      final analysis = _analyzeSingleFace(face);
      faceAnalyses.add(analysis);
    }

    final bestFace = _selectBestFace(faceAnalyses);
    final isIdealPose = _isIdealFacePose(bestFace);

    return FaceAnalysisResult(
      faceCount: faces.length,
      faceAnalyses: faceAnalyses,
      bestFace: bestFace,
      hasMultipleFaces: faces.length > 1,
      isIdealPose: isIdealPose,
      rejectionReason: _getRejectionReason(faceAnalyses, faces.length > 1),
      multipleFacesInfo: faces.length > 1 ? _getMultipleFacesInfo(faceAnalyses) : null,
    );
  }

  FaceAnalysis _analyzeSingleFace(Face face) {
    // Safe access to face properties with null checks
    final eulerY = face.headEulerAngleY ?? 0;
    final eulerX = face.headEulerAngleX ?? 0;
    final eulerZ = face.headEulerAngleZ ?? 0;

    final bool isYawAcceptable = eulerY.abs() <= maxHeadYaw;
    final bool isPitchAcceptable = eulerX.abs() <= maxHeadPitch;
    final bool isRollAcceptable = eulerZ.abs() <= maxHeadRoll;
    final bool eyesVisible = _areEyesVisible(face);
    final bool eyesOpen = _areEyesOpen(face);
    final bool isCentered = _isFaceCentered(face);
    final bool isGoodSize = _isFaceGoodSize(face);

    final double qualityScore = _calculateFaceQualityScore(
      eulerY,
      eulerX,
      eulerZ,
      eyesVisible,
      eyesOpen,
      isCentered,
      isGoodSize,
    );

    return FaceAnalysis(
      face: face,
      eulerY: eulerY,
      eulerX: eulerX,
      eulerZ: eulerZ,
      isYawAcceptable: isYawAcceptable,
      isPitchAcceptable: isPitchAcceptable,
      isRollAcceptable: isRollAcceptable,
      eyesVisible: eyesVisible,
      eyesOpen: eyesOpen,
      isCentered: isCentered,
      isGoodSize: isGoodSize,
      qualityScore: qualityScore,
    );
  }

  bool _areEyesVisible(Face face) {
    // Check if eye landmarks are available
    final leftEye = face.landmarks[FaceLandmarkType.leftEye];
    final rightEye = face.landmarks[FaceLandmarkType.rightEye];

    return leftEye != null && rightEye != null;
  }

  bool _areEyesOpen(Face face) {
    final leftEye = face.leftEyeOpenProbability ?? 0;
    final rightEye = face.rightEyeOpenProbability ?? 0;
    return leftEye > 0.7 && rightEye > 0.7;
  }

  bool _isFaceCentered(Face face) {
    final rect = face.boundingBox;
    final centerX = rect.left + rect.width / 2;
    final centerY = rect.top + rect.height / 2;
    return (centerX - 0.5).abs() < 0.4 && (centerY - 0.5).abs() < 0.4;
  }

  bool _isFaceGoodSize(Face face) {
    final area = face.boundingBox.width * face.boundingBox.height;
    return area >= minFaceSize * 0.8;
  }

  double _calculateFaceQualityScore(
      double yaw,
      double pitch,
      double roll,
      bool eyesVisible,
      bool eyesOpen,
      bool isCentered,
      bool isGoodSize,
      ) {
    double score = 1.0;

    // Angle penalties (strict)
    if (yaw.abs() > maxHeadYaw) {
      score -= 0.4;
    } else {
      score -= (yaw.abs() / maxHeadYaw) * 0.2;
    }

    if (pitch.abs() > maxHeadPitch) {
      score -= 0.4;
    } else {
      score -= (pitch.abs() / maxHeadPitch) * 0.2;
    }

    if (roll.abs() > maxHeadRoll) {
      score -= 0.3;
    } else {
      score -= (roll.abs() / maxHeadRoll) * 0.15;
    }

    // Feature penalties
    if (!eyesVisible) score -= 0.3;
    if (!eyesOpen) score -= 0.2;
    if (!isCentered) score -= 0.1;
    if (!isGoodSize) score -= 0.1;

    return score.clamp(0.0, 1.0);
  }

  FaceAnalysis _selectBestFace(List<FaceAnalysis> analyses) {
    return analyses.reduce((a, b) {
      final scoreA = _calculateComprehensiveScore(a);
      final scoreB = _calculateComprehensiveScore(b);
      return scoreA > scoreB ? a : b;
    });
  }

  double _calculateComprehensiveScore(FaceAnalysis analysis) {
    double score = analysis.qualityScore;

    // Bonus for centered faces
    final rect = analysis.face.boundingBox;
    final centerX = rect.left + rect.width / 2;
    final centerY = rect.top + rect.height / 2;
    final centrality = 1.0 - (sqrt(pow(centerX - 0.5, 2) + pow(centerY - 0.5, 2)));

    // Bonus for larger faces
    final sizeBonus = (rect.width * rect.height) * 2;

    return score + centrality * 0.2 + sizeBonus;
  }

  bool _isIdealFacePose(FaceAnalysis analysis) {
    return analysis.isYawAcceptable &&
        analysis.isPitchAcceptable &&
        analysis.isRollAcceptable &&
        analysis.eyesVisible &&
        analysis.eyesOpen;
  }

  Map<String, dynamic> _getMultipleFacesInfo(List<FaceAnalysis> analyses) {
    return {
      'primaryFaceIndex': analyses.indexOf(_selectBestFace(analyses)),
      'faceSizes': analyses.map((a) => a.face.boundingBox.width * a.face.boundingBox.height).toList(),
      'facePositions': analyses.map((a) {
        final rect = a.face.boundingBox;
        return {'x': rect.left + rect.width / 2, 'y': rect.top + rect.height / 2};
      }).toList(),
    };
  }

  String? _getRejectionReason(
      List<FaceAnalysis> analyses,
      bool hasMultipleFaces,
      ) {
    if (hasMultipleFaces) {
      return "Multiple faces detected. Please upload a photo with only one person.";
    }

    final bestFace = _selectBestFace(analyses);

    if (!bestFace.isYawAcceptable) {
      final direction = bestFace.eulerY > 0 ? "right" : "left";
      return "Please face directly towards the camera. Your head is turned too far to the $direction.";
    }

    if (!bestFace.isPitchAcceptable) {
      final direction = bestFace.eulerX > 0 ? "down" : "up";
      return "Please keep your head level. Your head is tilted too far $direction.";
    }

    if (!bestFace.isRollAcceptable) {
      return "Please keep your head straight. Your head is tilted too much to the side.";
    }

    if (!bestFace.eyesVisible) {
      return "Eyes not clearly visible. Please ensure both eyes are clearly visible in the photo.";
    }

    if (!bestFace.eyesOpen) {
      return "Eyes appear closed. Please keep both eyes open for the photo.";
    }
    return null;
  }
}

// class FaceAnalysisService {
//   static const double maxHeadYaw =
//       25.0; //max allowed left/right head turn (in degrees).
//   static const double maxHeadPitch = 105.0; //max allowed up/down head tilt.
//   static const double maxHeadRoll =
//       18.0; //max allowed “tilt to the shoulder” (like leaning your head sideways).
//   static const double minFaceSize = 0.15;
//
//   Future<FaceAnalysisResult> analyzeFace(File imageFile) async {
//     final faceDetector = FaceDetector(
//       options: FaceDetectorOptions(
//         enableContours: true,
//         enableLandmarks: true,
//         enableClassification: true,
//         enableTracking: false,
//         performanceMode: FaceDetectorMode.accurate,
//         minFaceSize: minFaceSize,
//       ),
//     );
//
//     try {
//       final inputImage = InputImage.fromFile(imageFile);
//       final faces = await faceDetector.processImage(inputImage);
//
//       if (faces.isEmpty) {
//         return FaceAnalysisResult.noFace();
//       }
//
//       return _analyzeFaceDetails(faces);
//     } catch (e) {
//       debugPrint("Face analysis error: $e");
//       return FaceAnalysisResult.noFace();
//     } finally {
//       await faceDetector.close();
//     }
//   }
//
//   FaceAnalysisResult _analyzeFaceDetails(List<Face> faces) {
//     final List<FaceAnalysis> faceAnalyses = [];
//
//     for (final face in faces) {
//       final analysis = _analyzeSingleFace(face);
//       faceAnalyses.add(analysis);
//     }
//
//     final bestFace = _selectBestFace(faceAnalyses);
//     final isIdealPose = _isIdealFacePose(bestFace);
//
//     return FaceAnalysisResult(
//       faceCount: faces.length,
//       faceAnalyses: faceAnalyses,
//       bestFace: bestFace,
//       hasMultipleFaces: faces.length > 1,
//       isIdealPose: isIdealPose,
//       rejectionReason: _getRejectionReason(faceAnalyses, faces.length > 1),
//     );
//   }
//
//   FaceAnalysis _analyzeSingleFace(Face face) {
//     // Safe access to face properties with null checks
//     final eulerY = face.headEulerAngleY ?? 0;
//     final eulerX = face.headEulerAngleX ?? 0;
//     final eulerZ = face.headEulerAngleZ ?? 0;
//
//     final bool isYawAcceptable = eulerY.abs() <= maxHeadYaw;
//     final bool isPitchAcceptable = eulerX.abs() <= maxHeadPitch;
//     final bool isRollAcceptable = eulerZ.abs() <= maxHeadRoll;
//     final bool eyesVisible = _areEyesVisible(face);
//     final bool eyesOpen = _areEyesOpen(face);
//     final bool isCentered = _isFaceCentered(face);
//     final bool isGoodSize = _isFaceGoodSize(face);
//
//     final double qualityScore = _calculateFaceQualityScore(
//       eulerY,
//       eulerX,
//       eulerZ,
//       eyesVisible,
//       eyesOpen,
//       isCentered,
//       isGoodSize,
//     );
//
//     return FaceAnalysis(
//       face: face,
//       eulerY: eulerY,
//       eulerX: eulerX,
//       eulerZ: eulerZ,
//       isYawAcceptable: isYawAcceptable,
//       isPitchAcceptable: isPitchAcceptable,
//       isRollAcceptable: isRollAcceptable,
//       eyesVisible: eyesVisible,
//       eyesOpen: eyesOpen,
//       isCentered: isCentered,
//       isGoodSize: isGoodSize,
//       qualityScore: qualityScore,
//     );
//   }
//
//   bool _areEyesVisible(Face face) {
//     // Check if eye landmarks are available
//     final leftEye = face.landmarks[FaceLandmarkType.leftEye];
//     final rightEye = face.landmarks[FaceLandmarkType.rightEye];
//
//     return leftEye != null && rightEye != null;
//   }
//
//   bool _areEyesOpen(Face face) {
//     final leftEye = face.leftEyeOpenProbability ?? 0;
//     final rightEye = face.rightEyeOpenProbability ?? 0;
//     return leftEye > 0.7 && rightEye > 0.7;
//   }
//
//   bool _isFaceCentered(Face face) {
//     final rect = face.boundingBox;
//     final centerX = rect.left + rect.width / 2;
//     final centerY = rect.top + rect.height / 2;
//     return (centerX - 0.5).abs() < 0.4 && (centerY - 0.5).abs() < 0.4;
//   }
//
//   bool _isFaceGoodSize(Face face) {
//     final area = face.boundingBox.width * face.boundingBox.height;
//     return area >= minFaceSize * 0.8;
//   }
//
//   double _calculateFaceQualityScore(
//     double yaw,
//     double pitch,
//     double roll,
//     bool eyesVisible,
//     bool eyesOpen,
//     bool isCentered,
//     bool isGoodSize,
//   ) {
//     double score = 1.0;
//
//     // Angle penalties (strict)
//     if (yaw.abs() > maxHeadYaw) {
//       score -= 0.4;
//     } else {
//       score -= (yaw.abs() / maxHeadYaw) * 0.2;
//     }
//
//     if (pitch.abs() > maxHeadPitch) {
//       score -= 0.4;
//     } else {
//       score -= (pitch.abs() / maxHeadPitch) * 0.2;
//     }
//
//     if (roll.abs() > maxHeadRoll) {
//       score -= 0.3;
//     } else {
//       score -= (roll.abs() / maxHeadRoll) * 0.15;
//     }
//
//     // Feature penalties
//     if (!eyesVisible) score -= 0.3;
//     if (!eyesOpen) score -= 0.2;
//     if (!isCentered) score -= 0.1;
//     if (!isGoodSize) score -= 0.1;
//
//     return score.clamp(0.0, 1.0);
//   }
//
//   FaceAnalysis _selectBestFace(List<FaceAnalysis> analyses) {
//     return analyses.reduce((a, b) => a.qualityScore > b.qualityScore ? a : b);
//   }
//
//   bool _isIdealFacePose(FaceAnalysis analysis) {
//     return analysis.isYawAcceptable &&
//         analysis.isPitchAcceptable &&
//         analysis.isRollAcceptable &&
//         analysis.eyesVisible &&
//         analysis.eyesOpen;
//   }
//
//   String? _getRejectionReason(
//     List<FaceAnalysis> analyses,
//     bool hasMultipleFaces,
//   ) {
//     if (hasMultipleFaces) {
//       return "Multiple faces detected. Please upload a photo with only one person.";
//     }
//
//     final bestFace = _selectBestFace(analyses);
//
//     if (!bestFace.isYawAcceptable) {
//       final direction = bestFace.eulerY > 0 ? "right" : "left";
//       return "Please face directly towards the camera. Your head is turned too far to the $direction.";
//     }
//
//     if (!bestFace.isPitchAcceptable) {
//       final direction = bestFace.eulerX > 0 ? "down" : "up";
//       return "Please keep your head level. Your head is tilted too far $direction.";
//     }
//
//     if (!bestFace.isRollAcceptable) {
//       return "Please keep your head straight. Your head is tilted too much to the side.";
//     }
//
//     if (!bestFace.eyesVisible) {
//       return "Eyes not clearly visible. Please ensure both eyes are clearly visible in the photo.";
//     }
//
//     if (!bestFace.eyesOpen) {
//       return "Eyes appear closed. Please keep both eyes open for the photo.";
//     }
//     return null;
//   }
// }
