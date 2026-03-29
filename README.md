# photo_validation_and_enhancement

A Flutter package for comprehensive photo quality validation and enhancement.

## Features

- **Quality Validation**:
    - Blur detection (variance-of-Laplacian).
    - Face presence and pose detection (yaw, pitch, roll, size).
    - Eye visibility and state (open/closed).
    - Coverage detection (masks, hands, glasses).
- **Enhancement**:
    - Background removal (white background segmenter).
    - Adaptive brightness and contrast adjustment.
    - Color-preserving image enhancement.
    - Face recentering and cropping.

## Getting Started

Add the package to your `pubspec.yaml`:

```yaml
dependencies:
  photo_validation_and_enhancement:
    path: packages/photo_validation_and_enhancement
```

## Usage

```dart
import 'package:photo_validation_and_enhancement/photo_validation_and_enhancement.dart';

final validator = ImageQualityGateService();
final result = await validator.validate(imageFile);

if (result.isAccepted) {
  // Proceed with enhancement
  final enhancer = ImageEnhancementService();
  final enhancedFile = await enhancer.enhanceImage(imageFile);
} else {
  print('Rejection Reason: ${result.rejectionReason}');
}
```

## Dependencies

- `google_mlkit_face_detection`
- `google_mlkit_selfie_segmentation`
- `image`
- `exif`
- `path_provider`

## License

MIT
