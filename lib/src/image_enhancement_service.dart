import 'dart:io';

import 'package:image/image.dart' as img;
import 'package:path_provider/path_provider.dart';

import 'image_analysis_service.dart';
import 'models/enhancement_params.dart';
import 'models/image_stats.dart';

/// Service for adaptive image enhancement including brightness, contrast, and sharpening.
class ImageEnhancementService {
  final ImageAnalysisService _analysisService = ImageAnalysisService();

  /// Enhances the [imageFile] using adaptive algorithms based on image statistics.
  ///
  /// Applies noise reduction, histogram equalization, and selective brightness 
  /// adjustment while attempting to preserve natural skin tones.
  Future<File> enhanceImage(File imageFile) async {
    // Analyze image first
    final stats = await _analysisService.analyzeImage(imageFile);
    final params = _analysisService.calculateEnhancementParams(stats);

    final image = img.decodeImage(await imageFile.readAsBytes());
    if (image == null) return imageFile;

    // Create a copy to avoid modifying original
    final enhanced = img.Image.from(image);

    // Apply camera-specific pre-processing
    if (params.applyNoiseReduction) {
      _applyNoiseReduction(enhanced);
    }

    // Apply histogram equalization if needed
    if (params.applyHistogramEqualization) {
      _applyHistogramEqualization(enhanced);
    }

    // Apply selective enhancement with adaptive brightness
    _applySelectiveEnhancementAdaptive(enhanced, params, stats);

    // Apply sharpening if needed (adaptive strength)
    if (params.applySharpening) {
      _applySharpeningFilter(enhanced, stats);
    }

    final tempDir = await getTemporaryDirectory();
    final outputFile = File(
        '${tempDir.path}/enhanced_${DateTime.now().millisecondsSinceEpoch}.jpg'
    );
    await outputFile.writeAsBytes(img.encodeJpg(enhanced, quality: 95));
    return outputFile;
  }

  void _applySelectiveEnhancementAdaptive(
      img.Image image,
      EnhancementParams params,
      ImageStats stats,
      ) {
    for (int y = 0; y < image.height; y++) {
      for (int x = 0; x < image.width; x++) {
        final pixel = image.getPixel(x, y);

        if (!_isWhiteBackground(pixel)) {
          final enhancedPixel = _enhancePixelAdaptive(
            pixel,
            params.brightnessMultiplier,
            params.saturationMultiplier,
            stats.averageLuminance,
          );
          image.setPixel(x, y, enhancedPixel);
        }
      }
    }
  }

  bool _isWhiteBackground(img.Color pixel) {
    return pixel.r > 240 && pixel.g > 240 && pixel.b > 240;
  }

  img.Color _enhancePixelAdaptive(
      img.Color pixel,
      double brightnessMultiplier,
      double saturationMultiplier,
      int avgLuminance,
      ) {
    final hsl = _rgbToHsl(pixel.r.toInt(), pixel.g.toInt(), pixel.b.toInt());

    double enhancedLightness;
    if (hsl[2] < 0.3) {
      enhancedLightness = hsl[2] * (brightnessMultiplier * 1.1);
    } else if (hsl[2] > 0.7) {
      enhancedLightness = hsl[2] * (brightnessMultiplier * 0.9);
    } else {
      enhancedLightness = hsl[2] * brightnessMultiplier;
    }
    enhancedLightness = enhancedLightness.clamp(0.0, 1.0);

    final originalSaturation = hsl[1];

    return _hslToRgb(hsl[0], originalSaturation, enhancedLightness);
  }

  void _applyNoiseReduction(img.Image image) {
    final temp = img.Image.from(image);

    for (int y = 1; y < image.height - 1; y++) {
      for (int x = 1; x < image.width - 1; x++) {
        final pixel = temp.getPixel(x, y);

        if (_isWhiteBackground(pixel)) continue;

        int r = 0, g = 0, b = 0, count = 0;

        for (int dy = -1; dy <= 1; dy++) {
          for (int dx = -1; dx <= 1; dx++) {
            final neighbor = temp.getPixel(x + dx, y + dy);
            if (!_isWhiteBackground(neighbor)) {
              r += neighbor.r.toInt();
              g += neighbor.g.toInt();
              b += neighbor.b.toInt();
              count++;
            }
          }
        }

        if (count > 0) {
          final avgR = r ~/ count;
          final avgG = g ~/ count;
          final avgB = b ~/ count;

          final blendedR = ((pixel.r * 0.7) + (avgR * 0.3)).round().clamp(0, 255);
          final blendedG = ((pixel.g * 0.7) + (avgG * 0.3)).round().clamp(0, 255);
          final blendedB = ((pixel.b * 0.7) + (avgB * 0.3)).round().clamp(0, 255);

          image.setPixel(x, y, img.ColorRgb8(blendedR, blendedG, blendedB));
        }
      }
    }
  }

  void _applyHistogramEqualization(img.Image image) {
    final histogram = List<int>.filled(256, 0);
    int totalPixels = 0;

    for (int y = 0; y < image.height; y++) {
      for (int x = 0; x < image.width; x++) {
        final pixel = image.getPixel(x, y);
        if (!_isWhiteBackground(pixel)) {
          final luminance = (0.299 * pixel.r + 0.587 * pixel.g + 0.114 * pixel.b).round();
          histogram[luminance]++;
          totalPixels++;
        }
      }
    }

    if (totalPixels == 0) return;

    final cdf = List<int>.filled(256, 0);
    cdf[0] = histogram[0];
    for (int i = 1; i < 256; i++) {
      cdf[i] = cdf[i - 1] + histogram[i];
    }

    final lookupTable = List<int>.filled(256, 0);
    final cdfMin = cdf.firstWhere((value) => value > 0);

    for (int i = 0; i < 256; i++) {
      lookupTable[i] = ((cdf[i] - cdfMin) * 255 / (totalPixels - cdfMin)).round().clamp(0, 255);
    }

    for (int y = 0; y < image.height; y++) {
      for (int x = 0; x < image.width; x++) {
        final pixel = image.getPixel(x, y);
        if (!_isWhiteBackground(pixel)) {
          final r = lookupTable[pixel.r.toInt()];
          final g = lookupTable[pixel.g.toInt()];
          final b = lookupTable[pixel.b.toInt()];

          final blendedR = ((pixel.r * 0.5) + (r * 0.5)).round().clamp(0, 255);
          final blendedG = ((pixel.g * 0.5) + (g * 0.5)).round().clamp(0, 255);
          final blendedB = ((pixel.b * 0.5) + (b * 0.5)).round().clamp(0, 255);

          image.setPixel(x, y, img.ColorRgb8(blendedR, blendedG, blendedB));
        }
      }
    }
  }

  void _applySharpeningFilter(img.Image image, ImageStats stats) {
    final temp = img.Image.from(image);

    double amount;
    if (stats.isCameraImage) {
      amount = stats.averageLuminance < 100 ? 0.4 : 0.35;
    } else {
      amount = 0.25;
    }

    for (int y = 1; y < image.height - 1; y++) {
      for (int x = 1; x < image.width - 1; x++) {
        final pixel = temp.getPixel(x, y);

        if (_isWhiteBackground(pixel)) continue;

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

  List<double> _rgbToHsl(int r, int g, int b) {
    final red = r / 255.0;
    final green = g / 255.0;
    final blue = b / 255.0;

    final max = [red, green, blue].reduce((a, b) => a > b ? a : b);
    final min = [red, green, blue].reduce((a, b) => a < b ? a : b);

    double hue, saturation, lightness;
    lightness = (max + min) / 2.0;

    if (max == min) {
      hue = saturation = 0.0;
    } else {
      final delta = max - min;
      saturation = lightness > 0.5 ? delta / (2.0 - max - min) : delta / (max + min);

      if (max == red) {
        hue = (green - blue) / delta + (green < blue ? 6.0 : 0.0);
      } else if (max == green) {
        hue = (blue - red) / delta + 2.0;
      } else {
        hue = (red - green) / delta + 4.0;
      }
      hue /= 6.0;
    }

    return [hue, saturation, lightness];
  }

  img.Color _hslToRgb(double h, double s, double l) {
    double r, g, b;

    if (s == 0.0) {
      r = g = b = l;
    } else {
      double hue2rgb(double p, double q, double t) {
        if (t < 0.0) t += 1.0;
        if (t > 1.0) t -= 1.0;
        if (t < 1.0 / 6.0) return p + (q - p) * 6.0 * t;
        if (t < 1.0 / 2.0) return q;
        if (t < 2.0 / 3.0) return p + (q - p) * (2.0 / 3.0 - t) * 6.0;
        return p;
      }

      final q = l < 0.5 ? l * (1.0 + s) : l + s - l * s;
      final p = 2.0 * l - q;

      r = hue2rgb(p, q, h + 1.0 / 3.0);
      g = hue2rgb(p, q, h);
      b = hue2rgb(p, q, h - 1.0 / 3.0);
    }

    return img.ColorRgb8(
      (r * 255).round().clamp(0, 255),
      (g * 255).round().clamp(0, 255),
      (b * 255).round().clamp(0, 255),
    );
  }
}
