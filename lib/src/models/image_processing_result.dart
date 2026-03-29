import 'dart:io';

import 'face_analysis_result.dart';

class ImageProcessingResult {
  final File? image;
  final FaceAnalysisResult? faceAnalysis;
  final bool isSuccess;
  final String errorMessage;
  final Map<String, dynamic>? processingSteps;

  ImageProcessingResult.success({
    required this.image,
    required this.faceAnalysis,
    required this.processingSteps,
  }) : isSuccess = true, errorMessage = '';

  ImageProcessingResult.error(this.errorMessage)
      : isSuccess = false,
        image = null,
        faceAnalysis = null,
        processingSteps = null;
}