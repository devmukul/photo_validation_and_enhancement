import 'dart:io';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'models/face_analysis.dart';
import 'models/face_analysis_result.dart';

/// Service for detecting and analyzing multiple faces to find the best candidate.
class FaceAnalysisService {
  /// Analyzes the [imageFile] to find all faces and determine the best candidate for processing.
  ///
  /// Returns a [FaceAnalysisResult] containing details on all detected faces.
  Future<FaceAnalysisResult> analyzeFace(File imageFile) async {
    final faceDetector = FaceDetector(
      options: FaceDetectorOptions(
        enableContours: true,
        enableClassification: true,
        enableLandmarks: true,
        performanceMode: FaceDetectorMode.accurate,
      ),
    );

    final List<Face> faces = await faceDetector.processImage(
      InputImage.fromFilePath(imageFile.path),
    );

    if (faces.isEmpty) {
      return FaceAnalysisResult.noFace();
    }

    final analyses = faces.map((face) => _analyzeFace(face)).toList();
    final bestFace = _findBestFace(analyses);

    return FaceAnalysisResult(
      faceCount: faces.length,
      faceAnalyses: analyses,
      bestFace: bestFace,
      hasMultipleFaces: faces.length > 1,
      isIdealPose: bestFace.qualityScore > 0.8,
    );
  }

  FaceAnalysis _analyzeFace(Face face) {
    final double yaw = face.headEulerAngleY ?? 0;
    final double pitch = face.headEulerAngleX ?? 0;
    final double roll = face.headEulerAngleZ ?? 0;

    final bool isYawOk = yaw.abs() < 12;
    final bool isPitchOk = pitch.abs() < 12;
    final bool isRollOk = roll.abs() < 12;

    final bool eyesOpen = (face.leftEyeOpenProbability ?? 1.0) > 0.6 &&
        (face.rightEyeOpenProbability ?? 1.0) > 0.6;

    final rect = face.boundingBox;
    final bool isCentered = rect.left > 0.1 && rect.right < 0.9;
    final bool isGoodSize = rect.width > 0.25;

    const double baseScore = 1.0;
    final double finalScore = baseScore * (eyesOpen ? 1.0 : 0.5);

    return FaceAnalysis(
      face: face,
      eulerY: yaw,
      eulerX: pitch,
      eulerZ: roll,
      isYawAcceptable: isYawOk,
      isPitchAcceptable: isPitchOk,
      isRollAcceptable: isRollOk,
      eyesVisible: true,
      eyesOpen: eyesOpen,
      isCentered: isCentered,
      isGoodSize: isGoodSize,
      qualityScore: finalScore,
    );
  }

  FaceAnalysis _findBestFace(List<FaceAnalysis> analyses) {
    return analyses.reduce((curr, next) => curr.qualityScore > next.qualityScore ? curr : next);
  }
}
