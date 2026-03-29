import 'dart:io';

import 'face_analysis_result.dart';

/// Result of an image processing operation, containing the resulting [File] and analysis metadata.
class ImageProcessingResult {
  /// The resulting image file if operation was successful.
  final File? image;

  /// Analysis of the face(s) in the processed image.
  final FaceAnalysisResult? faceAnalysis;

  /// Whether the operation completed successfully.
  final bool isSuccess;

  /// Error message if [isSuccess] is false.
  final String errorMessage;

  /// Detailed results of individual processing steps.
  final Map<String, dynamic>? processingSteps;

  /// Creates a successful [ImageProcessingResult].
  ImageProcessingResult.success({
    required this.image,
    required this.faceAnalysis,
    required this.processingSteps,
  }) : isSuccess = true, errorMessage = '';

  /// Creates a failed [ImageProcessingResult] with an [errorMessage].
  ImageProcessingResult.error(this.errorMessage)
      : isSuccess = false,
        image = null,
        faceAnalysis = null,
        processingSteps = null;
}