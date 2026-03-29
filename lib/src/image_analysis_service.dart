import 'dart:io';
import 'package:image/image.dart' as img;
import 'models/image_stats.dart';
import 'models/enhancement_params.dart';

/// Service for calculating statistical distribution of pixels (luminance, contrast) in an image.
class ImageAnalysisService {
  /// Analyzes the [imageFile] and returns [ImageStats] detailing its color and light distribution.
  ///
  /// This analysis is typically used to pre-calculate enhancement parameters like adaptive brightness.
  Future<ImageStats> analyzeImage(File imageFile) async {
    final bytes = await imageFile.readAsBytes();
    final img.Image? image = img.decodeImage(bytes);
    
    if (image == null) {
      return ImageStats(
        averageLuminance: 128,
        minLuminance: 0,
        maxLuminance: 255,
        contrast: 1.0,
        histogram: List.filled(256, 0),
      );
    }

    final histogram = List<int>.filled(256, 0);
    double totalLuminance = 0;
    int minL = 255;
    int maxL = 0;
    int shadowPixels = 0;
    int highlightPixels = 0;

    for (int y = 0; y < image.height; y += 4) {
      for (int x = 0; x < image.width; x += 4) {
        final pixel = image.getPixel(x, y);
        final l = pixel.luminance.toInt().clamp(0, 255);
        histogram[l]++;
        totalLuminance += l;
        if (l < minL) minL = l;
        if (l > maxL) maxL = l;
        if (l < 60) shadowPixels++;
        if (l > 190) highlightPixels++;
      }
    }

    final totalPixels = (image.width / 4).ceil() * (image.height / 4).ceil();
    final avgL = totalPixels > 0 ? (totalLuminance / totalPixels).round() : 128;
    final contrast = maxL - minL > 0 ? (maxL - minL).toDouble() : 1.0;

    return ImageStats(
      averageLuminance: avgL,
      minLuminance: minL,
      maxLuminance: maxL,
      contrast: contrast,
      histogram: histogram,
      isCameraImage: true, // Assuming true for this utility
      dynamicRange: contrast / 255.0,
      shadowPixels: shadowPixels,
      highlightPixels: highlightPixels,
    );
  }

  /// Calculates the best enhancement parameters based on the provided [stats].
  EnhancementParams calculateEnhancementParams(ImageStats stats) {
    double brightnessMult = 1.0;
    if (stats.averageLuminance < 100) {
      brightnessMult = 1.0 + (100 - stats.averageLuminance) / 200.0;
    } else if (stats.averageLuminance > 180) {
      brightnessMult = 0.9;
    }

    return EnhancementParams(
      brightnessMultiplier: brightnessMult,
      saturationMultiplier: 1.0,
      applyHistogramEqualization: stats.contrast < 80,
      applyNoiseReduction: true,
      applySharpening: true,
    );
  }
}
