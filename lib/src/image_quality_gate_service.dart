import 'dart:io';
import 'dart:math';

import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:image/image.dart' as img;

import 'covered_face_detection_service.dart';
import 'models/face_analysis.dart';

/// Result returned by [ImageQualityGateService.validate].
class QualityGateResult {
  /// `null` means the image passed all checks.
  final String? rejectionReason;

  /// Best detected face — available only when [rejectionReason] is null.
  final FaceAnalysis? bestFace;

  const QualityGateResult._({this.rejectionReason, this.bestFace});

  factory QualityGateResult.passed(FaceAnalysis bestFace) =>
      QualityGateResult._(bestFace: bestFace);

  factory QualityGateResult.rejected(String reason) =>
      QualityGateResult._(rejectionReason: reason);

  bool get isAccepted => rejectionReason == null;
}

/// Single entry-point for ALL pre-processing image quality checks.
///
/// Order of checks (fail-fast):
///   1. Blur — whole-image variance-of-Laplacian (no face detection needed)
///   2. Face presence & pose (yaw / pitch / roll limits, size)
///   3. Eyes visible & open
///   4. Face coverage (mask / hand / glasses)
class ImageQualityGateService {
  // ── Thresholds ──────────────────────────────────────────────────────────────

  /// Variance-of-Laplacian on the 0–1 luminance scale.
  /// Values below this indicate a blurry/out-of-focus image.
  static const double _blurVarianceThreshold = 0.0003;

  static const double _maxHeadYaw   = 25.0;
  static const double _maxHeadPitch = 105.0;
  static const double _maxHeadRoll  = 18.0;
  static const double _minFaceSize  = 0.15;

  final CoveredFaceDetectionService _coveredFaceService =
      CoveredFaceDetectionService();

  // ── Public API ──────────────────────────────────────────────────────────────

  Future<QualityGateResult> validate(File imageFile) async {
    // ── 1. BLUR CHECK (fast, no face detection required) ─────────────────────
    final blurResult = await _checkBlur(imageFile);
    if (blurResult != null) return QualityGateResult.rejected(blurResult);

    // ── 2. FACE DETECTION ────────────────────────────────────────────────────
    final faceResult = await _detectAndAnalyzeFace(imageFile);
    if (faceResult is String) return QualityGateResult.rejected(faceResult);

    final bestFace = faceResult as FaceAnalysis;

    // ── 3. FACE COVERAGE ─────────────────────────────────────────────────────
    final isCovered = await _coveredFaceService.isFaceCovered(
      imageFile,
      bestFace,
    );
    if (isCovered) {
      return QualityGateResult.rejected(
        'Face is partially covered. Ensure clear visibility of eyes, nose, and mouth.',
      );
    }

    return QualityGateResult.passed(bestFace);
  }

  // ── Private helpers ─────────────────────────────────────────────────────────

  /// Returns an error string if the image is too blurry, or null if it's sharp.
  Future<String?> _checkBlur(File imageFile) async {
    try {
      final bytes = await imageFile.readAsBytes();
      final image  = img.decodeImage(bytes);
      if (image == null) return null; // Can't decode — let later steps handle it

      final gray = img.grayscale(img.Image.from(image));

      // Sample the centre 50 % of the image where the face is most likely to be.
      final x0 = gray.width  ~/ 4;
      final y0 = gray.height ~/ 4;
      final x1 = gray.width  * 3 ~/ 4;
      final y1 = gray.height * 3 ~/ 4;

      final laplacians = <double>[];

      for (int y = y0 + 1; y < y1 - 1; y += 3) {
        for (int x = x0 + 1; x < x1 - 1; x += 3) {
          final c = gray.getPixel(x,     y    ).luminance;
          final l = gray.getPixel(x - 1, y    ).luminance;
          final r = gray.getPixel(x + 1, y    ).luminance;
          final t = gray.getPixel(x,     y - 1).luminance;
          final b = gray.getPixel(x,     y + 1).luminance;
          laplacians.add((4 * c - l - r - t - b).abs().toDouble());
        }
      }

      if (laplacians.isEmpty) return null;

      // Variance of Laplacian — the standard blur metric.
      final mean     = laplacians.reduce((a, b) => a + b) / laplacians.length;
      final variance = laplacians
              .map((v) => (v - mean) * (v - mean))
              .reduce((a, b) => a + b) /
          laplacians.length;

      if (variance < _blurVarianceThreshold) {
        return 'Image is too blurry. Please take a clearer photo where your face is in focus.';
      }
      return null;
    } catch (_) {
      return null; // Don't block on error — let face detection decide
    }
  }

  /// Returns a [FaceAnalysis] on success, or a rejection [String] on failure.
  Future<Object> _detectAndAnalyzeFace(File imageFile) async {
    final detector = FaceDetector(
      options: FaceDetectorOptions(
        enableContours: true,
        enableLandmarks: true,
        enableClassification: true,
        enableTracking: false,
        performanceMode: FaceDetectorMode.accurate,
        minFaceSize: _minFaceSize,
      ),
    );

    try {
      final faces = await detector.processImage(InputImage.fromFile(imageFile));

      if (faces.isEmpty) {
        return 'No face detected. Please take a clear photo showing your full face.';
      }
      if (faces.length > 1) {
        return 'Multiple faces detected. Please upload a photo with only one person.';
      }

      return _analyzeSingleFace(faces.first);
    } on _RejectionException catch (e) {
      return e.message;          // specific rejection message from pose / size checks
    } catch (e) {
      return 'Error analysing face. Please try again.';
    } finally {
      await detector.close();
    }
  }

  FaceAnalysis _analyzeSingleFace(Face face) {
    final eulerY = face.headEulerAngleY ?? 0;
    final eulerX = face.headEulerAngleX ?? 0;
    final eulerZ = face.headEulerAngleZ ?? 0;

    final isYawAcceptable   = eulerY.abs() <= _maxHeadYaw;
    final isPitchAcceptable = eulerX.abs() <= _maxHeadPitch;
    final isRollAcceptable  = eulerZ.abs() <= _maxHeadRoll;

    final leftEye  = face.landmarks[FaceLandmarkType.leftEye];
    final rightEye = face.landmarks[FaceLandmarkType.rightEye];
    final eyesVisible = leftEye != null && rightEye != null;

    final leftEyeOpen  = face.leftEyeOpenProbability  ?? 0;
    final rightEyeOpen = face.rightEyeOpenProbability ?? 0;
    final eyesOpen = leftEyeOpen > 0.6 && rightEyeOpen > 0.6;

    final area        = face.boundingBox.width * face.boundingBox.height;
    final isGoodSize  = area >= _minFaceSize * 0.8;

    // Build a quality score for the FaceAnalysis model (kept for downstream compat)
    double score = 1.0;
    if (!isYawAcceptable)   score -= 0.4;
    if (!isPitchAcceptable) score -= 0.4;
    if (!isRollAcceptable)  score -= 0.3;
    if (!eyesVisible)       score -= 0.3;
    if (!eyesOpen)          score -= 0.2;
    if (!isGoodSize)        score -= 0.1;
    score = score.clamp(0.0, 1.0);

    // Rejection checks — ordered by severity
    if (!isYawAcceptable) {
      throw _RejectionException(
        'Please face directly towards the camera. '
        'Your head is turned too far to the ${eulerY > 0 ? "right" : "left"}.',
      );
    }
    if (!isPitchAcceptable) {
      throw _RejectionException(
        'Please keep your head level. '
        'Your head is tilted too far ${eulerX > 0 ? "down" : "up"}.',
      );
    }
    if (!isRollAcceptable) {
      throw _RejectionException(
        'Please keep your head straight. Your head is tilted too much to the side.',
      );
    }
    if (!eyesVisible) {
      throw _RejectionException(
        'Eyes not clearly visible. Please ensure both eyes are clearly visible.',
      );
    }
    if (!eyesOpen) {
      throw _RejectionException(
        'Eyes appear closed. Please keep both eyes open for the photo.',
      );
    }
    if (!isGoodSize) {
      throw _RejectionException(
        'Please move closer to the camera so your face fills more of the frame.',
      );
    }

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
      isCentered: true,
      isGoodSize: isGoodSize,
      qualityScore: score,
    );
  }
}

class _RejectionException implements Exception {
  final String message;
  _RejectionException(this.message);
}
