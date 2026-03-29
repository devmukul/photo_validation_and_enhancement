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

### 🚀 Quick Start: Quality Validation

```dart
import 'package:photo_validation_and_enhancement/photo_validation_and_enhancement.dart';

final validator = ImageQualityGateService();
final result = await validator.validate(imageFile);

if (result.isAccepted) {
  print('Image is high quality!');
} else {
  print('Rejection Reason: ${result.rejectionReason}');
}
```

---

### ✨ Individual Enhancement Features

#### 1. Background Removal (White Background)
Removes the background and replaces it with pure white using AI segmentation and professional alpha blending.
```dart
final bgService = BackgroundRemovalService();
final File whiteBgImage = await bgService.removeBackground(imageFile);
```

#### 2. Adaptive Brightness & Contrast
Automatically analyzes image statistics and applies optimal brightness and contrast adjustments.
```dart
final enhancementService = ImageEnhancementService();
final File enhancedImage = await enhancementService.enhanceImage(imageFile);
```

#### 3. Color-Preserving Enhancement
Applies sharpening and noise reduction while strictly preserving the original colors and skin tones.
```dart
final colorPreservingService = ColorPreservingEnhancementService();
final File polishedImage = await colorPreservingService.enhanceImage(imageFile);
```

#### 4. Face Recentering & Cropping
Uses ML Kit to detect the face and intelligently re-center, zoom, and crop the image for a professional portrait look.
```dart
final recenterService = FaceRecenterService();
final File centeredImage = await recenterService.recenterFace(imageFile);
```

---

## Dependencies

- `google_mlkit_face_detection`
- `google_mlkit_selfie_segmentation`
- `image`
- `exif`
- `path_provider`

## License

MIT
