/// A Flutter package for comprehensive photo quality validation and enhancement.
///
/// Features include blur detection, face pose analysis, background removal,
/// and image enhancement (brightness, contrast, and scaling).
library photo_validation_and_enhancement;

export 'src/background_removal_service.dart';
export 'src/blur_detection_service.dart';
export 'src/covered_face_detection_service.dart';
export 'src/face_analysis_service.dart';
export 'src/face_recenter_service.dart';
export 'src/image_analysis_service.dart';
export 'src/image_enhancement_service.dart';
export 'src/image_enhancement_service_color_preserving.dart';
export 'src/image_quality_gate_service.dart';

// Export models
export 'src/models/enhancement_params.dart';
export 'src/models/face_analysis.dart';
export 'src/models/face_analysis_result.dart';
export 'src/models/image_processing_result.dart';
export 'src/models/image_stats.dart';
