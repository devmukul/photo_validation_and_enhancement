import 'dart:io';
import 'dart:math';
import 'dart:math' as img;

import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:google_mlkit_selfie_segmentation/google_mlkit_selfie_segmentation.dart';
import 'package:image/image.dart' as img;
import 'package:path_provider/path_provider.dart';

class FaceRecenterService {
  // --- CONFIGURATION ---
  static const int TARGET_SIZE = 1200;  // Increased from 800 for better quality

  // 1. TOP MARGIN: 15px space above hair
  static const int FIXED_TOP_MARGIN_PX = 10;

  // 2. HAIR: 3.0 covers high hairstyles
  static const double HAIR_FOREHEAD_MULTIPLIER = 2.7;

  // 3. SHOULDER: 0.85 covers neck and shoulders
  static const double SHOULDER_RATIO = 0.70;

  // White Background Color
  static final img.Color WHITE_COLOR = img.ColorRgb8(255, 255, 255);

  final FaceDetector _faceDetector = FaceDetector(
    options: FaceDetectorOptions(
      enableContours: false,
      enableLandmarks: true,
      performanceMode: FaceDetectorMode.accurate,
    ),
  );

  Future<File> recenterFace(File imageFile) async {
    try {
      // 1. Decode & Fix Orientation
      final imageBytes = await imageFile.readAsBytes();
      var originalImage = img.decodeImage(imageBytes);
      if (originalImage == null) return imageFile;

      originalImage = img.bakeOrientation(originalImage);

      // 2. Detect Faces
      final tempDir = await getTemporaryDirectory();
      final tempFile = File('${tempDir.path}/temp_detect_${DateTime.now().millisecondsSinceEpoch}.jpg');
      await tempFile.writeAsBytes(img.encodeJpg(originalImage, quality: 100));  // Max quality to prevent artifacts

      final inputImage = InputImage.fromFile(tempFile);
      final faces = await _faceDetector.processImage(inputImage);

      if (await tempFile.exists()) await tempFile.delete();

      if (faces.isEmpty) return _fallbackProcess(originalImage);

      final face = _selectBestFace(faces);

      // --- STEP 1: STRICT CROP (Only Person Part, No Blank Space) ---
      final croppedImage = _step1_StrictCrop(originalImage, face);

      // --- STEP 2: ZOOM TO 1028 (Maintain Ratio) ---
      final zoomedImage = _step2_ZoomTo1028(croppedImage);

      // --- STEP 3: PLACE ON 1028x1028 WHITE CANVAS ---
      return _step3_PlaceOnCanvas(zoomedImage);

    } catch (e) {
      print('Face recenter error: $e');
      return imageFile;
    }
  }

  Face _selectBestFace(List<Face> faces) {
    if (faces.length == 1) return faces.first;
    faces.sort((a, b) {
      final areaA = a.boundingBox.width * a.boundingBox.height;
      final areaB = b.boundingBox.width * b.boundingBox.height;
      return areaB.compareTo(areaA);
    });
    return faces.first;
  }

  // --- STEP 1: STRICT CROP ALGORITHM ---
  img.Image _step1_StrictCrop(img.Image original, Face face) {
    final rect = face.boundingBox;

    // A. Calculate Hair Top
    double hairTopY;
    final leftEye = face.landmarks[FaceLandmarkType.leftEye];
    final rightEye = face.landmarks[FaceLandmarkType.rightEye];

    if (leftEye != null && rightEye != null) {
      final eyeY = (leftEye.position.y + rightEye.position.y) / 2;
      final foreheadDist = eyeY - rect.top;
      hairTopY = eyeY - (foreheadDist * HAIR_FOREHEAD_MULTIPLIER);
    } else {
      hairTopY = rect.top - (rect.height * 0.8);
    }

    // B. Calculate "Ideal" Vertical Boundaries
    final idealTop = (hairTopY - FIXED_TOP_MARGIN_PX).floor();
    final idealBottom = (rect.bottom + (rect.height * SHOULDER_RATIO)).ceil();
    final idealHeight = idealBottom - idealTop;

    // Width = height so the crop is square, centered on the face center X
    final idealWidth = idealHeight;
    final halfW = idealWidth ~/ 2;

    // C. Symmetric horizontal window centered on face — pad with white if image is narrow
    // Face center X in pixel coordinates (ML Kit returns absolute pixels)
    final faceCenterX = rect.center.dx.round();
    final srcLeft  = faceCenterX - halfW;   // may be negative
    final srcRight = faceCenterX + halfW;   // may exceed original.width

    // Clamp to image bounds for the actual copy
    final clampedLeft  = max(0, srcLeft);
    final clampedRight = min(original.width, srcRight);

    // Vertical Clamp
    final actualY      = max(0, idealTop);
    final actualBottom = min(original.height, idealBottom);
    final actualH      = actualBottom - actualY;

    if (clampedRight - clampedLeft <= 0 || actualH <= 0) return original;

    // D. Crop only the visible source region
    final srcCrop = img.copyCrop(
      original,
      x: clampedLeft,
      y: actualY,
      width: clampedRight - clampedLeft,
      height: actualH,
    );

    // E. Create idealWidth × actualH white canvas so the face is always centered.
    //    When the photo is wide enough this is just a normal crop (pasteX = 0).
    //    When the face is near an edge, the canvas is padded with white on that side.
    final canvas = img.Image(width: idealWidth, height: actualH, numChannels: 3);
    img.fill(canvas, color: WHITE_COLOR);

    // Paste offset: how far to the right of the canvas left edge the cropped region starts
    final pasteX = clampedLeft - srcLeft;  // = 0 when srcLeft >= 0; = |srcLeft| when left-padded
    img.compositeImage(canvas, srcCrop, dstX: pasteX, dstY: 0);

    return canvas;
  }

  // --- STEP 2: ZOOM TO 1028 (Maintain Ratio) ---
  img.Image _step2_ZoomTo1028(img.Image cropped) {
    int newWidth;
    int newHeight;

    // Scale so the LARGEST dimension hits 1028.

    if (cropped.width >= cropped.height) {
      // WIDER (or Square)
      newWidth = TARGET_SIZE;
      newHeight = (cropped.height * (TARGET_SIZE / cropped.width)).round();
    } else {
      // TALLER
      newHeight = TARGET_SIZE;
      newWidth = (cropped.width * (TARGET_SIZE / cropped.height)).round();
    }

    return img.copyResize(
      cropped,
      width: newWidth,
      height: newHeight,
      interpolation: img.Interpolation.average,  // Highest quality interpolation available
    );
  }

  // --- STEP 3: PLACE ON ADAPTIVE WHITE CANVAS ---
  Future<File> _step3_PlaceOnCanvas(img.Image zoomedImage) async {
    // 1. Calculate adaptive canvas size to minimize white space
    final aspectRatio = zoomedImage.width / zoomedImage.height;
    int canvasWidth, canvasHeight;
    
    if (aspectRatio > 1.0) {
      // Wider image - use full width
      canvasWidth = TARGET_SIZE;
      canvasHeight = (TARGET_SIZE / aspectRatio).round().clamp(TARGET_SIZE ~/ 2, TARGET_SIZE);
    } else {
      // Taller image - use full height
      canvasHeight = TARGET_SIZE;
      canvasWidth = (TARGET_SIZE * aspectRatio).round().clamp(TARGET_SIZE ~/ 2, TARGET_SIZE);
    }
    
    // Ensure minimum size and even dimensions for better compression
    canvasWidth = (canvasWidth ~/ 2) * 2;
    canvasHeight = (canvasHeight ~/ 2) * 2;

    // 2. Create adaptive canvas
    final canvas = img.Image(
      width: canvasWidth,
      height: canvasHeight,
      numChannels: 3,
    );

    // 3. Fill White
    img.fill(canvas, color: WHITE_COLOR);

    // 4. Center Paste
    final dstX = (canvasWidth - zoomedImage.width) ~/ 2;
    final dstY = (canvasHeight - zoomedImage.height) ~/ 2;

    img.compositeImage(canvas, zoomedImage, dstX: dstX, dstY: dstY);

    // 4. Save
    final tempDir = await getTemporaryDirectory();
    final outputFile = File('${tempDir.path}/final_1028_${DateTime.now().millisecondsSinceEpoch}.jpg');
    await outputFile.writeAsBytes(img.encodeJpg(canvas, quality: 95));

    return outputFile;
  }

  Future<File> _fallbackProcess(img.Image original) async {
    final zoomed = _step2_ZoomTo1028(original);
    return _step3_PlaceOnCanvas(zoomed);
  }
}

// class FaceRecenterService {
//   // --- SETTINGS ---
//   static const int TARGET_OUTPUT_SIZE = 1024;
//   static const int FIXED_TOP_MARGIN_PX = 10; // Exact pixel space above hair
//   static const double SHOULDER_RATIO = 0.45; // Space below chin
//
//   Future<File> recenterFace(File imageFile) async {
//     final faceDetector = FaceDetector(
//       options: FaceDetectorOptions(
//         enableContours: false,
//         enableLandmarks: true, // Essential for dynamic hair calculation
//         performanceMode: FaceDetectorMode.accurate,
//       ),
//     );
//
//     try {
//       // 1. Decode and FIX ORIENTATION (The fix for "Single Color" bug)
//       final imageBytes = await imageFile.readAsBytes();
//       var image = img.decodeImage(imageBytes);
//
//       if (image == null) return imageFile;
//
//       // CRITICAL: Bake orientation ensures pixels match what ML Kit sees.
//       // Without this, cropping often yields black/solid screens on phone photos.
//       image = img.bakeOrientation(image);
//
//       // 2. Detect Faces
//       // We must save the baked image to a temp file so ML Kit reads the same orientation
//       final tempDir = await getTemporaryDirectory();
//       final tempFile = File('${tempDir.path}/temp_detect_${DateTime.now().millisecondsSinceEpoch}.jpg');
//       await tempFile.writeAsBytes(img.encodeJpg(image));
//
//       final inputImage = InputImage.fromFile(tempFile);
//       final faces = await faceDetector.processImage(inputImage);
//
//       // Clean up temp file
//       await tempFile.delete().catchError((_) {});
//
//       if (faces.isEmpty) {
//         return _fallbackCrop(image);
//       }
//
//       // 3. Select Best Face
//       final bestFace = _selectBestFace(faces, image.width, image.height);
//
//       // 4. Smart Crop
//       return _dynamicCrop(image, bestFace);
//
//     } catch (e) {
//       print('Face recenter error: $e');
//       // Attempt fallback if image is valid
//       try {
//         final image = img.decodeImage(await imageFile.readAsBytes());
//         if (image != null) return _fallbackCrop(img.bakeOrientation(image));
//       } catch (_) {}
//       return imageFile;
//     } finally {
//       await faceDetector.close();
//     }
//   }
//
//   Face _selectBestFace(List<Face> faces, int width, int height) {
//     if (faces.length == 1) return faces.first;
//     // Sort by largest area
//     faces.sort((a, b) {
//       final areaA = a.boundingBox.width * a.boundingBox.height;
//       final areaB = b.boundingBox.width * b.boundingBox.height;
//       return areaB.compareTo(areaA);
//     });
//     return faces.first;
//   }
//
//   Future<File> _dynamicCrop(img.Image originalImage, Face face) async {
//     final rect = face.boundingBox;
//
//     // --- A. DYNAMIC HAIR CALCULATION ---
//     // Instead of a fixed ratio, we measure the person's forehead.
//     // 1. Find Eye Line
//     final leftEye = face.landmarks[FaceLandmarkType.leftEye];
//     final rightEye = face.landmarks[FaceLandmarkType.rightEye];
//
//     double hairTopY;
//
//     if (leftEye != null && rightEye != null) {
//       // Average Eye Y position
//       final eyeY = (leftEye.position.y + rightEye.position.y) / 2;
//
//       // Calculate "Forehead Height" (Eyes to Top of Face Box)
//       // The bounding box top is usually the hairline or slightly below.
//       final foreheadDist = eyeY - rect.top;
//
//       // ESTIMATION:
//       // A human head top is typically 2.0x to 2.5x the forehead height above the eyes.
//       // If someone has high hair, this dynamic measurement scales with their face.
//       final estimatedHeadTop = eyeY - (foreheadDist * 2.8); // 2.8 factor covers hair volume
//
//       hairTopY = estimatedHeadTop;
//     } else {
//       // Fallback if landmarks fail: 60% of face height above box
//       hairTopY = rect.top - (rect.height * 0.6);
//     }
//
//     // --- B. APPLY MARGINS ---
//
//     // 1. Top: Hair Top - Fixed 10px
//     // Note: We clamp to 0 to not go off-screen
//     final cropTopY = (hairTopY - FIXED_TOP_MARGIN_PX);
//
//     // 2. Bottom: Chin + Shoulder Space
//     final cropBottomY = rect.bottom + (rect.height * SHOULDER_RATIO);
//
//     // --- C. CALCULATE SQUARE CROP ---
//
//     final contentHeight = cropBottomY - cropTopY;
//     final cropSize = contentHeight; // Make it square
//
//     // Center X on the face
//     final centerX = rect.center.dx;
//     // Center Y on our calculated zone
//     final centerY = cropTopY + (contentHeight / 2);
//
//     // Top-Left Coordinates
//     int x = (centerX - (cropSize / 2)).toInt();
//     int y = (centerY - (cropSize / 2)).toInt();
//     int size = cropSize.toInt();
//
//     // --- D. SAFETY CLAMPING (Prevents Crashing/Black Bars) ---
//
//     // 1. Check Image Boundaries
//     if (x < 0) x = 0;
//     if (y < 0) y = 0;
//
//     // 2. If crop is larger than image, cap it
//     if (size > originalImage.width) size = originalImage.width;
//     if (size > originalImage.height) size = originalImage.height;
//
//     // 3. If shifting pushed us over edge, pull back
//     if (x + size > originalImage.width) x = originalImage.width - size;
//     if (y + size > originalImage.height) y = originalImage.height - size;
//
//     // --- E. EXECUTE ---
//
//     final cropped = img.copyCrop(
//       originalImage,
//       x: x,
//       y: y,
//       width: size,
//       height: size,
//     );
//
//     final resized = img.copyResize(
//       cropped,
//       width: TARGET_OUTPUT_SIZE,
//       height: TARGET_OUTPUT_SIZE,
//       interpolation: img.Interpolation.cubic, // High quality resizing
//     );
//
//     final tempDir = await getTemporaryDirectory();
//     final outputFile = File('${tempDir.path}/centered_${DateTime.now().millisecondsSinceEpoch}.jpg');
//
//     await outputFile.writeAsBytes(img.encodeJpg(resized, quality: 95));
//     return outputFile;
//   }
//
//   Future<File> _fallbackCrop(img.Image image) async {
//     // Simple Center Crop
//     final size = min(image.width, image.height);
//     final x = (image.width - size) ~/ 2;
//     final y = (image.height - size) ~/ 2;
//
//     final cropped = img.copyCrop(image, x: x, y: y, width: size, height: size);
//     final resized = img.copyResize(cropped, width: TARGET_OUTPUT_SIZE, height: TARGET_OUTPUT_SIZE);
//
//     final tempDir = await getTemporaryDirectory();
//     final outputFile = File('${tempDir.path}/fallback_${DateTime.now().millisecondsSinceEpoch}.jpg');
//     await outputFile.writeAsBytes(img.encodeJpg(resized, quality: 90));
//     return outputFile;
//   }
// }
// class FaceRecenterService {
//   // Ratios relative to the detected Face Height
//   static const double UPPER_PADDING_RATIO = 0.20; // 20% space above head
//   static const double SHOULDER_RATIO = 0.45; // 45% space below chin for shoulders
//
//   // Output Resolution
//   static const int TARGET_OUTPUT_SIZE = 1024;
//
//   Future<File> recenterFace(File imageFile) async {
//     // 1. Initialize Detector
//     final faceDetector = FaceDetector(
//       options: FaceDetectorOptions(
//         enableContours: false, // Bounding box is sufficient for general dimensions
//         enableLandmarks: true, // Used for tie-breaking best face
//         performanceMode: FaceDetectorMode.accurate,
//       ),
//     );
//
//     try {
//       // 2. Detect Faces
//       final inputImage = InputImage.fromFile(imageFile);
//       final faces = await faceDetector.processImage(inputImage);
//
//       if (faces.isEmpty) {
//         print("No faces detected, using fallback.");
//         return _fallbackCrop(imageFile);
//       }
//
//       // 3. Decode Image for manipulation
//       final imageBytes = await imageFile.readAsBytes();
//       final image = img.decodeImage(imageBytes);
//
//       if (image == null) {
//         return imageFile;
//       }
//
//       // 4. Select the best face
//       final bestFace = _selectBestFace(faces, image.width, image.height);
//
//       // 5. Crop
//       return _processAndCropImage(image, bestFace);
//
//     } catch (e) {
//       print('Face recenter error: $e');
//       return _fallbackCrop(imageFile);
//     } finally {
//       await faceDetector.close();
//     }
//   }
//
//   Face _selectBestFace(List<Face> faces, int imageWidth, int imageHeight) {
//     if (faces.length == 1) return faces.first;
//
//     Face? bestFace;
//     double bestScore = -1;
//
//     for (final face in faces) {
//       final rect = face.boundingBox;
//
//       // Calculate area
//       final area = rect.width * rect.height;
//
//       // Calculate distance from center of image
//       final faceCenterX = rect.center.dx;
//       final faceCenterY = rect.center.dy;
//
//       final imgCenterX = imageWidth / 2;
//       final imgCenterY = imageHeight / 2;
//
//       final dist = sqrt(pow(faceCenterX - imgCenterX, 2) + pow(faceCenterY - imgCenterY, 2));
//       final maxDist = sqrt(pow(imgCenterX, 2) + pow(imgCenterY, 2));
//
//       // Normalize distance (0 to 1, where 0 is center)
//       final normalizedDist = dist / maxDist;
//
//       // Score: Larger area and closer to center is better
//       // Weighting size more heavily than position
//       final score = area * (1 - (normalizedDist * 0.5));
//
//       if (score > bestScore) {
//         bestScore = score;
//         bestFace = face;
//       }
//     }
//
//     return bestFace ?? faces.first;
//   }
//
//   Future<File> _processAndCropImage(img.Image originalImage, Face face) async {
//     final rect = face.boundingBox;
//
//     // --- 1. Calculate Dimensions based on "Hair to Chin" ---
//
//     // ML Kit BoundingBox Height is effectively "Hair to Chin" (roughly)
//     final faceHeight = rect.height;
//
//     // Calculate required vertical padding
//     final topPadding = faceHeight * UPPER_PADDING_RATIO;
//     final bottomPadding = faceHeight * SHOULDER_RATIO;
//
//     // Defines the vertical "Zone of Interest" (Space + Face + Shoulder)
//     final zoneTop = rect.top - topPadding;
//     final zoneBottom = rect.bottom + bottomPadding;
//     final zoneHeight = zoneBottom - zoneTop;
//
//     // --- 2. Calculate Crop Box ---
//
//     // We want a square crop based on the Zone Height
//     final cropSize = zoneHeight.toInt();
//
//     // Calculate the Center of our "Zone of Interest"
//     final zoneCenterY = zoneTop + (zoneHeight / 2);
//     final zoneCenterX = rect.center.dx; // Center horizontally on the face
//
//     // Calculate Top-Left coordinates for the crop
//     int cropX = (zoneCenterX - (cropSize / 2)).toInt();
//     int cropY = (zoneCenterY - (cropSize / 2)).toInt();
//
//     // --- 3. Handle Boundaries (Clamp) ---
//     // If the calculations push the box outside the image, we shift it back
//     // so we don't get a crash or black bars (unless necessary).
//
//     // Constrain X
//     if (cropX < 0) cropX = 0;
//     if (cropX + cropSize > originalImage.width) {
//       cropX = originalImage.width - cropSize;
//     }
//
//     // Constrain Y
//     if (cropY < 0) cropY = 0;
//     if (cropY + cropSize > originalImage.height) {
//       cropY = originalImage.height - cropSize;
//     }
//
//     // Final safety check: if image is smaller than calculated crop, use min dimension
//     int finalSize = cropSize;
//     if (finalSize > originalImage.width) finalSize = originalImage.width;
//     if (finalSize > originalImage.height) finalSize = originalImage.height;
//
//     // --- 4. Perform Crop ---
//     final cropped = img.copyCrop(
//       originalImage,
//       x: cropX,
//       y: cropY,
//       width: finalSize,
//       height: finalSize,
//     );
//
//     // --- 5. Resize to Standard Output ---
//     final resized = img.copyResize(
//       cropped,
//       width: TARGET_OUTPUT_SIZE,
//       height: TARGET_OUTPUT_SIZE,
//       interpolation: img.Interpolation.cubic, // Better quality
//     );
//
//     // --- 6. Save ---
//     final tempDir = await getTemporaryDirectory();
//     final outputFile = File('${tempDir.path}/centered_${DateTime.now().millisecondsSinceEpoch}.jpg');
//
//     await outputFile.writeAsBytes(img.encodeJpg(resized, quality: 95));
//
//     return outputFile;
//   }
//
//   Future<File> _fallbackCrop(File imageFile) async {
//     final image = img.decodeImage(await imageFile.readAsBytes());
//     if (image == null) return imageFile;
//
//     final size = min(image.width, image.height);
//     final x = (image.width - size) ~/ 2;
//     final y = (image.height - size) ~/ 2;
//
//     final cropped = img.copyCrop(image, x: x, y: y, width: size, height: size);
//     final resized = img.copyResize(cropped, width: TARGET_OUTPUT_SIZE, height: TARGET_OUTPUT_SIZE);
//
//     final tempDir = await getTemporaryDirectory();
//     final outputFile = File('${tempDir.path}/fallback_${DateTime.now().millisecondsSinceEpoch}.jpg');
//     await outputFile.writeAsBytes(img.encodeJpg(resized, quality: 90));
//
//     return outputFile;
//   }
// }

// class FaceRecenterService {
//   static const double FACE_VERTICAL_RATIO = 0.43; // Face position in final crop
//   static const double HEADROOM_RATIO = 0.25; // Space above head
//   static const double SHOULDER_RATIO = 0.35; // Space below chin
//   static const double SIDE_MARGIN_RATIO = 0.15; // Space on sides
//
//   Future<File> recenterFace(File imageFile) async {
//     final faceDetector = FaceDetector(
//       options: FaceDetectorOptions(
//         enableContours: false,
//         enableLandmarks: true, // Enable landmarks for better face analysis
//         enableClassification: false,
//         performanceMode: FaceDetectorMode.accurate,
//         minFaceSize: 0.1,
//       ),
//     );
//
//     try {
//       final inputImage = InputImage.fromFile(imageFile);
//       final faces = await faceDetector.processImage(inputImage);
//
//       if (faces.isEmpty) {
//         return _fallbackCrop(imageFile);
//       }
//
//       final image = img.decodeImage(await imageFile.readAsBytes());
//       if (image == null) {
//         return imageFile;
//       }
//
//       // Select best face from multiple faces
//       final bestFace = _selectBestFace(faces, image.width, image.height);
//       return _cropAroundFaceWithShoulders(image, bestFace, imageFile);
//
//     } catch (e, stackTrace) {
//       print('Face recenter error: $e');
//       return _fallbackCrop(imageFile);
//     } finally {
//       await faceDetector.close();
//     }
//   }
//
//   Face _selectBestFace(List<Face> faces, int imageWidth, int imageHeight) {
//     if (faces.length == 1) return faces.first;
//
//     // Score faces based on size and centrality
//     Face? bestFace;
//     double bestScore = -1;
//
//     for (final face in faces) {
//       final rect = face.boundingBox;
//       final faceSize = rect.width * rect.height;
//       final centerX = rect.left + rect.width / 2;
//       final centerY = rect.top + rect.height / 2;
//
//       // Calculate centrality score (closer to center is better)
//       final distanceFromCenter = sqrt(
//           pow(centerX - 0.5, 2) + pow(centerY - 0.5, 2)
//       );
//
//       // Combined score: bigger faces closer to center are better
//       final score = faceSize * (1 - distanceFromCenter);
//
//       if (score > bestScore) {
//         bestScore = score;
//         bestFace = face;
//       }
//     }
//
//     return bestFace ?? faces.first;
//   }
//
//   Future<File> _cropAroundFaceWithShoulders(
//       img.Image image,
//       Face face,
//       File originalFile,
//       ) async {
//     try {
//       final rect = face.boundingBox;
//
//       // Convert normalized coordinates to pixels
//       final faceWidthPx = (rect.width * image.width).toInt();
//       final faceHeightPx = (rect.height * image.height).toInt();
//       final faceCenterXPx = ((rect.left + rect.width / 2) * image.width).toInt();
//       final faceCenterYPx = ((rect.top + rect.height / 2) * image.height).toInt();
//
//       // Calculate face diameter (approximate)
//       final faceDiameter = max(faceWidthPx, faceHeightPx);
//
//       // Calculate crop dimensions with proper headroom and shoulders
//       final headroom = (faceDiameter * HEADROOM_RATIO).toInt();
//       final shoulderRoom = (faceDiameter * SHOULDER_RATIO).toInt();
//       final sideMargin = (faceDiameter * SIDE_MARGIN_RATIO).toInt();
//
//       // Calculate crop height (face + headroom + shoulders)
//       final cropHeight = faceDiameter + headroom + shoulderRoom;
//
//       // Use square crop for consistency
//       final cropSize = min(cropHeight, min(image.width, image.height));
//
//       // Calculate crop Y position to include forehead and shoulders
//       final foreheadY = _estimateForeheadPosition(face, image.height);
//       final cropY = (foreheadY - headroom).clamp(0, image.height - cropSize);
//
//       // Calculate crop X position (centered on face)
//       final cropX = (faceCenterXPx - cropSize ~/ 2).clamp(0, image.width - cropSize);
//
//       // Ensure we don't exceed image boundaries
//       final finalCropSize = min(cropSize, min(
//           image.width - cropX,
//           image.height - cropY
//       ));
//
//       if (finalCropSize <= 0) {
//         return _fallbackCrop(originalFile);
//       }
//
//       final cropped = img.copyCrop(
//         image,
//         x: cropX,
//         y: cropY.toInt(),
//         width: finalCropSize.toInt(),
//         height: finalCropSize.toInt(),
//       );
//
//       // Resize to standard size while maintaining aspect ratio
//       final resized = _resizeToStandard(cropped, 600);
//
//       final tempDir = await getTemporaryDirectory();
//       final outputFile = File(
//         '${tempDir.path}/face_centered_${DateTime.now().millisecondsSinceEpoch}.jpg',
//       );
//       await outputFile.writeAsBytes(img.encodeJpg(resized, quality: 95));
//       return outputFile;
//
//     } catch (e, stackTrace) {
//       print('Face cropping error: $e');
//       return _fallbackCrop(originalFile);
//     }
//   }
//
//   double _estimateForeheadPosition(Face face, int imageHeight) {
//     final rect = face.boundingBox;
//     final faceTopPx = (rect.top * imageHeight).toDouble();
//
//     // Use landmarks if available for more accurate forehead detection
//     final leftEye = face.landmarks[FaceLandmarkType.leftEye];
//     final rightEye = face.landmarks[FaceLandmarkType.rightEye];
//
//     if (leftEye != null && rightEye != null) {
//       final eyeYPx = ((leftEye.position.y + rightEye.position.y) / 2 * imageHeight);
//       // Forehead is approximately 1.5x eye-to-top distance above eyes
//       final eyeToTop = eyeYPx - faceTopPx;
//       return (faceTopPx - eyeToTop * 0.5).clamp(0, imageHeight.toDouble());
//     }
//
//     // Fallback: use face top with some buffer
//     return (faceTopPx - rect.height * imageHeight * 0.1).clamp(0, imageHeight.toDouble());
//   }
//
//   img.Image _resizeToStandard(img.Image image, int size) {
//     final aspectRatio = image.width / image.height;
//
//     if (aspectRatio > 1) {
//       // Wider than tall
//       return img.copyResize(image, width: size, height: (size / aspectRatio).toInt());
//     } else {
//       // Taller than wide or square
//       return img.copyResize(image, width: (size * aspectRatio).toInt(), height: size);
//     }
//   }
//
//   Future<File> _fallbackCrop(File imageFile) async {
//     final image = img.decodeImage(await imageFile.readAsBytes());
//     if (image == null) {
//       return imageFile;
//     }
//
//     // Center crop with safe margins
//     final size = (min(image.width, image.height) * 0.8).toInt();
//     final x = (image.width - size) ~/ 2;
//     final y = (image.height - size) ~/ 2;
//
//     final centered = img.copyCrop(image, x: x, y: y, width: size, height: size);
//     final resized = _resizeToStandard(centered, 600);
//
//     final tempDir = await getTemporaryDirectory();
//     final outputFile = File(
//       '${tempDir.path}/centered_${DateTime.now().millisecondsSinceEpoch}.jpg',
//     );
//     await outputFile.writeAsBytes(img.encodeJpg(resized, quality: 90));
//     return outputFile;
//   }
// }

// class FaceRecenterService {
//   Future<File> recenterFace(File imageFile) async {
//     final faceDetector = FaceDetector(
//       options: FaceDetectorOptions(
//         enableContours: false,
//         enableLandmarks: false,
//         enableClassification: false,
//         performanceMode: FaceDetectorMode.accurate,
//       ),
//     );
//     try {
//       final inputImage = InputImage.fromFile(imageFile);
//       final faces = await faceDetector.processImage(inputImage);
//       if (faces.isEmpty) {
//         return _fallbackCrop(imageFile);
//       }
//
//       final image = img.decodeImage(await imageFile.readAsBytes());
//       if (image == null) {
//         return imageFile;
//       }
//       return _cropAroundFace(image, faces.first, imageFile);
//     } catch (e, stackTrace) {
//       return imageFile;
//     } finally {
//       await faceDetector.close();
//     }
//   }
//
//   Future<File> _fallbackCrop(File imageFile) async {
//     final image = img.decodeImage(await imageFile.readAsBytes());
//     if (image == null) {
//       return imageFile;
//     }
//     final size = min(image.width, image.height);
//     final x = (image.width - size) ~/ 2;
//     final y = (image.height - size) ~/ 2;
//     final centered = img.copyCrop(image, x: x, y: y, width: size, height: size);
//     final resized = img.copyResize(centered, width: 600, height: 600);
//     final tempDir = await getTemporaryDirectory();
//     final outputFile = File(
//       '${tempDir.path}/centered_${DateTime.now().millisecondsSinceEpoch}.jpg',
//     );
//     await outputFile.writeAsBytes(img.encodeJpg(resized, quality: 90));
//     return outputFile;
//   }
//
//   Future<File> _cropAroundFace(
//     img.Image image,
//     Face face,
//     File originalFile,
//   ) async {
//     try {
//       final rect = face.boundingBox;
//       final faceHeight = rect.height;
//       final faceCenterX = rect.left + (rect.width / 2);
//       final faceCenterY = rect.top + (faceHeight / 2);
//       final topExtension = faceHeight * 0.45;
//       final bottomExtension = faceHeight * 0.8;
//       final desiredCropHeight = faceHeight + topExtension + bottomExtension;
//       final cropHeight = min(desiredCropHeight, image.height * 0.9);
//       final maxSquareSize = min(image.width, image.height).toDouble();
//       const desiredFaceVerticalRatio = 0.43; // 0 = top, 1 = bottom
//       const horizontalShiftPx =
//           15.0; // small push to show more right-side space
//       const extraTopPaddingPx = 30.0; // keeps a little more gap above head
//       double cropWidth = min(cropHeight, maxSquareSize);
//       final leftSpace = (faceCenterX - horizontalShiftPx)
//           .clamp(0, image.width.toDouble())
//           .toDouble();
//       final rightSpace = (image.width - faceCenterX + horizontalShiftPx)
//           .clamp(0, image.width.toDouble())
//           .toDouble();
//       final leftLimitedWidth = leftSpace * 2;
//       final rightLimitedWidth = rightSpace * 2;
//       final shiftedLimit = min(leftLimitedWidth, rightLimitedWidth);
//       if (shiftedLimit <= 0) {
//         return _fallbackCrop(originalFile);
//       }
//       cropWidth = min(cropWidth, shiftedLimit);
//       cropWidth = cropWidth.clamp(1, maxSquareSize);
//       if (cropWidth <= 0) {
//         return _fallbackCrop(originalFile);
//       }
//       double cropX = faceCenterX - (cropWidth / 2) - horizontalShiftPx;
//       double cropY = faceCenterY - (cropWidth * desiredFaceVerticalRatio);
//       cropY -= extraTopPaddingPx;
//       final zoomFactor =
//           (maxSquareSize - cropWidth) / max(maxSquareSize, 1); // 0..1
//       if (zoomFactor > 0) {
//         final topCompensation = faceHeight * 0.5 * zoomFactor;
//         cropY -= topCompensation;
//       }
//
//       final maxCropX = max(0.0, image.width - cropWidth);
//       final maxCropY = max(0.0, image.height - cropWidth);
//       final clampedCropX = cropX.clamp(0, maxCropX).toDouble();
//       final clampedCropY = cropY.clamp(0, maxCropY).toDouble();
//       if (clampedCropX != cropX || clampedCropY != cropY) {
//       }
//       cropX = clampedCropX;
//       cropY = clampedCropY;
//
//       final finalCropSize = cropWidth.toInt();
//       final finalX = cropX.toInt().clamp(0, image.width - finalCropSize);
//       final finalY = cropY.toInt().clamp(0, image.height - finalCropSize);
//
//       if (finalCropSize <= 0) {
//         return _fallbackCrop(originalFile);
//       }
//
//       final cropped = img.copyCrop(
//         image,
//         x: finalX,
//         y: finalY,
//         width: finalCropSize,
//         height: finalCropSize,
//       );
//
//       final resized = img.copyResize(cropped, width: 600, height: 600);
//
//       final tempDir = await getTemporaryDirectory();
//       final outputFile = File(
//         '${tempDir.path}/face_centered_${DateTime.now().millisecondsSinceEpoch}.jpg',
//       );
//       await outputFile.writeAsBytes(img.encodeJpg(resized, quality: 100));
//       return outputFile;
//     } catch (e, stackTrace) {
//       return _fallbackCrop(originalFile);
//     }
//   }
// }
