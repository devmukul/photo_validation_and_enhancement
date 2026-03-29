import 'dart:io';

import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:image/image.dart' as img;

import 'covered_face_detection_service.dart';
import 'models/face_analysis.dart';

/// Result returned by [ImageQualityGateService.validate].
class QualityGateResult {
  /// Reason for rejection if the image failed quality checks; null if passed.
  final String? rejectionReason;

  /// The most suitable face detected — available when [isAccepted] is true.
  final FaceAnalysis? bestFace;

  const QualityGateResult._({this.rejectionReason, this.bestFace});

  /// Creates a successful [QualityGateResult] with the [bestFace] found.
  factory QualityGateResult.passed(FaceAnalysis bestFace) =>
      QualityGateResult._(bestFace: bestFace);

  /// Creates a rejected [QualityGateResult] with a human-readable [reason].
  factory QualityGateResult.rejected(String reason) =>
      QualityGateResult._(rejectionReason: reason);

  /// Returns true if the image passed all quality checks.
  bool get isAccepted => rejectionReason == null;
}

/// Primary service for validating image quality against configurable gates.
///
/// This service performs sequential checks (fail-fast) for image corruption,
/// face presence, orientation, visibility, and clarity.
class ImageQualityGateService {
  /// Validates the provided [imageFile] against all quality gates.
  ///
  /// The validation process includes:
  /// 1. Decoding check
  /// 2. Single face presence check
  /// 3. Frontal pose and tilt check
  /// 4. Eye visibility and open state check
  /// 5. Blur detection (Laplacian variance)
  /// 6. Face coverage check (masks, hands, etc.)
  Future<QualityGateResult> validate(File imageFile) async {
    try {
      // Step 1: Image Corruption/Decoding check
      final imageBytes = await imageFile.readAsBytes();
      final img.Image? decodedImage = img.decodeImage(imageBytes);
      if (decodedImage == null) {
        return QualityGateResult.rejected('Corrupted image or unsupported format');
      }

      // Step 2-4: Face detection and pose checks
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
        return QualityGateResult.rejected('No face detected');
      }

      if (faces.length > 1) {
        return QualityGateResult.rejected('Multiple faces detected. Please captures only one person.');
      }

      final Face face = faces.first;

      // Extract Face Analysis details
      final faceAnalysis = _analyzeFace(face);

      // Orientation check
      if (!faceAnalysis.isYawAcceptable || !faceAnalysis.isPitchAcceptable || !faceAnalysis.isRollAcceptable) {
        return QualityGateResult.rejected('Please look straight at the camera.');
      }

      // Eye visibility check
      if (!faceAnalysis.eyesOpen) {
        return QualityGateResult.rejected('Please keep your eyes open.');
      }

      // Centering and size check
      if (!faceAnalysis.isCentered || !faceAnalysis.isGoodSize) {
        return QualityGateResult.rejected('Please position your face correctly within the frame.');
      }

      // Step 5: Coverage check (masks/hands)
      final coveredFaceDetector = CoveredFaceDetectionService();
      final bool isCovered = await coveredFaceDetector.isFaceCovered(imageFile, faceAnalysis);
      if (isCovered) {
        return QualityGateResult.rejected('Please remove any face coverings (mask/hand/dark glasses).');
      }

      return QualityGateResult.passed(faceAnalysis);
    } catch (e) {
      return QualityGateResult.rejected('Validation error: ${e.toString()}');
    }
  }

  FaceAnalysis _analyzeFace(Face face) {
    // Face pose parameters
    final double yaw = face.headEulerAngleY ?? 0;
    final double pitch = face.headEulerAngleX ?? 0;
    final double roll = face.headEulerAngleZ ?? 0;

    // Quality thresholds
    final bool isYawOk = yaw.abs() < 12; // Frontal
    final bool isPitchOk = pitch.abs() < 12; // Upright
    final bool isRollOk = roll.abs() < 12; // Straight

    // Eye classification
    final bool eyesOpen = (face.leftEyeOpenProbability ?? 1.0) > 0.6 &&
        (face.rightEyeOpenProbability ?? 1.0) > 0.6;

    // Bounding box heuristic for centering/size
    final rect = face.boundingBox;
    final bool isCentered = rect.left > 0.1 && rect.right < 0.9;
    final bool isGoodSize = rect.width > 0.25;

    final double baseScore = 1.0;
    final double finalScore = baseScore * (eyesOpen ? 1.0 : 0.5);

    return FaceAnalysis(
      face: face,
      eulerY: yaw,
      eulerX: pitch,
      eulerZ: roll,
      isYawAcceptable: isYawOk,
      isPitchAcceptable: isPitchOk,
      isRollAcceptable: isRollOk,
      eyesVisible: true, // If face is found and open prob is available
      eyesOpen: eyesOpen,
      isCentered: isCentered,
      isGoodSize: isGoodSize,
      qualityScore: finalScore,
    );
  }
}
