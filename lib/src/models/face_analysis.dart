import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';

/// Detailed analysis of a detected face, including orientation, feature visibility, and quality metrics.
class FaceAnalysis {
  /// The underlying [Face] object from ML Kit.
  final Face face;

  /// Rotation around the y-axis (yaw).
  final double eulerY;

  /// Rotation around the x-axis (pitch).
  final double eulerX;

  /// Rotation around the z-axis (roll).
  final double eulerZ;

  /// Whether the yaw is within acceptable frontal bounds.
  final bool isYawAcceptable;

  /// Whether the pitch is within acceptable upright bounds.
  final bool isPitchAcceptable;

  /// Whether the roll is within acceptable straight bounds.
  final bool isRollAcceptable;

  /// Whether eyes are deemed visible.
  final bool eyesVisible;

  /// Whether eyes are detected as open.
  final bool eyesOpen;

  /// Whether the face is sufficiently centered in the frame.
  final bool isCentered;

  /// Whether the face occupies a good proportion of the image.
  final bool isGoodSize;

  /// Overall quality score calculated from face visibility and orientation.
  final double qualityScore;

  /// Creates a [FaceAnalysis] with the given results.
  FaceAnalysis({
    required this.face,
    required this.eulerY,
    required this.eulerX,
    required this.eulerZ,
    required this.isYawAcceptable,
    required this.isPitchAcceptable,
    required this.isRollAcceptable,
    required this.eyesVisible,
    required this.eyesOpen,
    required this.isCentered,
    required this.isGoodSize,
    required this.qualityScore,
  });
}