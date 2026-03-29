import 'dart:io';

import 'package:image/image.dart' as img;
import 'package:path_provider/path_provider.dart';

import 'image_analysis_service.dart';
import 'models/image_stats.dart';

/// Service for image enhancement that strictly preserves original colors and skin tones.
///
/// This service only applies sharpening and noise reduction. It does NOT perform
/// any color, brightness, or saturation changes.
class ColorPreservingEnhancementService {
  final ImageAnalysisService _analysisService = ImageAnalysisService();

  /// Enhances the [imageFile] by applying subtle filters without changing color information.
  ///
  /// Useful for scenarios where original color fidelity is critical (e.g., identity verification).
  Future<File> enhanceImage(File imageFile) async {
    // Analyze image to determine if it's from camera
    final stats = await _analysisService.analyzeImage(imageFile);

    final image = img.decodeImage(await imageFile.readAsBytes());
    if (image == null) return imageFile;

    // Create a copy to avoid modifying original
    final enhanced = img.Image.from(image);

    // Apply camera-specific pre-processing (noise reduction)
    if (stats.isCameraImage) {
      _applySubtleNoiseReduction(enhanced);
    }

    // Apply subtle sharpening
    _applySubtleSharpening(enhanced, stats);

    final tempDir = await getTemporaryDirectory();
    final outputFile = File(
        '${tempDir.path}/polished_${DateTime.now().millisecondsSinceEpoch}.jpg'
    );
    await outputFile.writeAsBytes(img.encodeJpg(enhanced, quality: 95));
    return outputFile;
  }

  void _applySubtleNoiseReduction(img.Image image) {
    // Bilateral-like filter for noise reduction (very subtle)
    final temp = img.Image.from(image);

    for (int y = 1; y < image.height - 1; y++) {
      for (int x = 1; x < image.width - 1; x++) {
        final pixel = temp.getPixel(x, y);

        int r = 0, g = 0, b = 0, count = 0;

        for (int dy = -1; dy <= 1; dy++) {
          for (int dx = -1; dx <= 1; dx++) {
            final neighbor = temp.getPixel(x + dx, y + dy);
            r += neighbor.r.toInt();
            g += neighbor.g.toInt();
            b += neighbor.b.toInt();
            count++;
          }
        }

        if (count > 0) {
          final avgR = r ~/ count;
          final avgG = g ~/ count;
          final avgB = b ~/ count;

          final blendedR = ((pixel.r * 0.85) + (avgR * 0.15)).round().clamp(0, 255);
          final blendedG = ((pixel.g * 0.85) + (avgG * 0.15)).round().clamp(0, 255);
          final blendedB = ((pixel.b * 0.85) + (avgB * 0.15)).round().clamp(0, 255);

          image.setPixel(x, y, img.ColorRgb8(blendedR, blendedG, blendedB));
        }
      }
    }
  }

  void _applySubtleSharpening(img.Image image, ImageStats stats) {
    final temp = img.Image.from(image);

    // Subtle sharpening amount
    final amount = stats.isCameraImage ? 0.15 : 0.08;

    for (int y = 1; y < image.height - 1; y++) {
      for (int x = 1; x < image.width - 1; x++) {
        final pixel = temp.getPixel(x, y);

        final center = pixel;
        final left = temp.getPixel(x - 1, y);
        final right = temp.getPixel(x + 1, y);
        final top = temp.getPixel(x, y - 1);
        final bottom = temp.getPixel(x, y + 1);

        final sharpenedR = (center.r + amount * (5 * center.r - left.r - right.r - top.r - bottom.r)).round().clamp(0, 255);
        final sharpenedG = (center.g + amount * (5 * center.g - left.g - right.g - top.g - bottom.g)).round().clamp(0, 255);
        final sharpenedB = (center.b + amount * (5 * center.b - left.b - right.b - top.b - bottom.b)).round().clamp(0, 255);

        image.setPixel(x, y, img.ColorRgb8(sharpenedR, sharpenedG, sharpenedB));
      }
    }
  }
}
