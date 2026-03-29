import 'dart:ui';

import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';

import 'face_analysis.dart';

/// Result of a comprehensive face analysis, detailing findings across multiple faces if present.
class FaceAnalysisResult {
  /// Number of faces detected in the image.
  final int faceCount;

  /// List of detailed analysis for each detected face.
  final List<FaceAnalysis> faceAnalyses;

  /// The face deemed most suitable for further processing.
  final FaceAnalysis bestFace;

  /// Whether multiple faces were detected.
  final bool hasMultipleFaces;

  /// Whether the best face is in an ideal frontal pose.
  final bool isIdealPose;

  /// Human-readable rejection reason if quality checks failed.
  final String? rejectionReason;

  /// Additional metadata about detected faces.
  final Map<String, dynamic>? multipleFacesInfo;

  /// Creates a [FaceAnalysisResult] with the provided analysis data.
  FaceAnalysisResult({
    required this.faceCount,
    required this.faceAnalyses,
    required this.bestFace,
    required this.hasMultipleFaces,
    required this.isIdealPose,
    this.rejectionReason,
    this.multipleFacesInfo,
  });

  /// Creates a [FaceAnalysisResult] representing a state where no face was found.
  factory FaceAnalysisResult.noFace() {
    final dummyFace = FaceAnalysis(
      face: _createDummyFace(),
      eulerY: 0,
      eulerX: 0,
      eulerZ: 0,
      isYawAcceptable: false,
      isPitchAcceptable: false,
      isRollAcceptable: false,
      eyesVisible: false,
      eyesOpen: false,
      isCentered: false,
      isGoodSize: false,
      qualityScore: 0,
    );

    return FaceAnalysisResult(
      faceCount: 0,
      faceAnalyses: [dummyFace],
      bestFace: dummyFace,
      hasMultipleFaces: false,
      isIdealPose: false,
      rejectionReason: "No face detected",
    );
  }

  static Face _createDummyFace() {
    return Face(
      boundingBox: const Rect.fromLTWH(0.3, 0.3, 0.4, 0.4),
      trackingId: null,
      headEulerAngleY: 0,
      headEulerAngleX: 0,
      headEulerAngleZ: 0,
      smilingProbability: null,
      leftEyeOpenProbability: null,
      rightEyeOpenProbability: null,
      landmarks: {},
      contours: {},
    );
  }
}