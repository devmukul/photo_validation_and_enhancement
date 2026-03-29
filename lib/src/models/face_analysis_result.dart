import 'dart:ui';

import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';

import 'face_analysis.dart';

class FaceAnalysisResult {
  final int faceCount;
  final List<FaceAnalysis> faceAnalyses;
  final FaceAnalysis bestFace;
  final bool hasMultipleFaces;
  final bool isIdealPose;
  final String? rejectionReason;
  final Map<String, dynamic>? multipleFacesInfo;

  FaceAnalysisResult({
    required this.faceCount,
    required this.faceAnalyses,
    required this.bestFace,
    required this.hasMultipleFaces,
    required this.isIdealPose,
    this.rejectionReason,
    this.multipleFacesInfo,
  });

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