import 'dart:io';
import 'dart:math';

import 'package:image/image.dart' as img;
import 'package:path_provider/path_provider.dart';

import 'image_analysis_service.dart';
import 'models/enhancement_params.dart';
import 'models/image_stats.dart';

class ImageEnhancementService {
  final ImageAnalysisService _analysisService = ImageAnalysisService();

  /// Enhanced adaptive image enhancement
  Future<File> enhanceImage(File imageFile) async {
    // Analyze image first
    final stats = await _analysisService.analyzeImage(imageFile);
    final params = _analysisService.calculateEnhancementParams(stats);

    print('📊 Image Analysis:');
    print('  Average Luminance: ${stats.averageLuminance}');
    print('  Dynamic Range: ${(stats.dynamicRange * 100).toStringAsFixed(1)}%');
    print('  Camera Image: ${stats.isCameraImage}');
    print('  Brightness Multiplier: ${params.brightnessMultiplier.toStringAsFixed(2)}');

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

        // Check if pixel is not white (background)
        if (!_isWhiteBackground(pixel)) {
          // Use original HSL enhancement - preserves colors perfectly
          final enhancedPixel = _enhancePixelAdaptive(
            pixel,
            params.brightnessMultiplier,
            params.saturationMultiplier,
            stats.averageLuminance,
          );
          image.setPixel(x, y, enhancedPixel);
        }
        // White pixels remain unchanged
      }
    }
  }

  bool _isWhiteBackground(img.Color pixel) {
    // Consider pixel as white background if all RGB values are high
    return pixel.r > 240 && pixel.g > 240 && pixel.b > 240;
  }

  img.Color _enhancePixelAdaptive(
      img.Color pixel,
      double brightnessMultiplier,
      double saturationMultiplier,
      int avgLuminance,
      ) {
    // Convert to HSL for better color manipulation
    final hsl = _rgbToHsl(pixel.r.toInt(), pixel.g.toInt(), pixel.b.toInt());

    // Smart tone mapping: brighten shadows more than highlights
    double enhancedLightness;
    if (hsl[2] < 0.3) {
      // Shadows - apply stronger brightening
      enhancedLightness = hsl[2] * (brightnessMultiplier * 1.1);
    } else if (hsl[2] > 0.7) {
      // Highlights - apply gentler brightening to avoid overexposure
      enhancedLightness = hsl[2] * (brightnessMultiplier * 0.9);
    } else {
      // Midtones - apply normal brightening
      enhancedLightness = hsl[2] * brightnessMultiplier;
    }
    enhancedLightness = enhancedLightness.clamp(0.0, 1.0);

    // PRESERVE ORIGINAL SATURATION - do not enhance to keep exact color tone
    final originalSaturation = hsl[1];

    // Convert back to RGB with original saturation
    return _hslToRgb(hsl[0], originalSaturation, enhancedLightness);
  }

  /// Apply noise reduction for camera images
  void _applyNoiseReduction(img.Image image) {
    // Simple bilateral-like filter for noise reduction
    final temp = img.Image.from(image);

    for (int y = 1; y < image.height - 1; y++) {
      for (int x = 1; x < image.width - 1; x++) {
        final pixel = temp.getPixel(x, y);

        // Skip white background
        if (_isWhiteBackground(pixel)) continue;

        // Average with neighbors for noise reduction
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
          // Blend 70% original with 30% averaged for subtle noise reduction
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

  /// Apply histogram equalization for better contrast
  void _applyHistogramEqualization(img.Image image) {
    // Calculate histogram for non-white pixels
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

    // Calculate cumulative distribution function (CDF)
    final cdf = List<int>.filled(256, 0);
    cdf[0] = histogram[0];
    for (int i = 1; i < 256; i++) {
      cdf[i] = cdf[i - 1] + histogram[i];
    }

    // Create lookup table for equalization
    final lookupTable = List<int>.filled(256, 0);
    final cdfMin = cdf.firstWhere((value) => value > 0);

    for (int i = 0; i < 256; i++) {
      lookupTable[i] = ((cdf[i] - cdfMin) * 255 / (totalPixels - cdfMin)).round().clamp(0, 255);
    }

    // Apply equalization to non-white pixels
    for (int y = 0; y < image.height; y++) {
      for (int x = 0; x < image.width; x++) {
        final pixel = image.getPixel(x, y);
        if (!_isWhiteBackground(pixel)) {
          final r = lookupTable[pixel.r.toInt()];
          final g = lookupTable[pixel.g.toInt()];
          final b = lookupTable[pixel.b.toInt()];

          // Blend 50% equalized with 50% original for subtle effect
          final blendedR = ((pixel.r * 0.5) + (r * 0.5)).round().clamp(0, 255);
          final blendedG = ((pixel.g * 0.5) + (g * 0.5)).round().clamp(0, 255);
          final blendedB = ((pixel.b * 0.5) + (b * 0.5)).round().clamp(0, 255);

          image.setPixel(x, y, img.ColorRgb8(blendedR, blendedG, blendedB));
        }
      }
    }
  }

  /// Apply adaptive sharpening filter (strength based on image type)
  void _applySharpeningFilter(img.Image image, ImageStats stats) {
    final temp = img.Image.from(image);

    // Adaptive sharpening amount
    double amount;
    if (stats.isCameraImage) {
      // Camera images need more sharpening
      amount = stats.averageLuminance < 100 ? 0.4 : 0.35;
    } else {
      // Gallery images are usually already sharp
      amount = 0.25;
    }

    // Unsharp mask kernel
    for (int y = 1; y < image.height - 1; y++) {
      for (int x = 1; x < image.width - 1; x++) {
        final pixel = temp.getPixel(x, y);

        // Skip white background
        if (_isWhiteBackground(pixel)) continue;

        // Calculate sharpened value using unsharp mask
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
      hue = saturation = 0.0; // achromatic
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
      r = g = b = l; // achromatic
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

  /// ========== LAB COLOR SPACE (Professional Enhancement) ==========

  /// Enhanced pixel processing using LAB color space
  /// LAB separates luminance from color, preventing color shifts
  img.Color _enhancePixelLAB(
      img.Color pixel,
      double brightnessMultiplier,
      double saturationMultiplier,
      ) {
    // Convert RGB → LAB
    final lab = _rgbToLab(pixel.r.toInt(), pixel.g.toInt(), pixel.b.toInt());

    // Check if skin tone - apply gentler enhancement
    final isSkin = _isSkinTone(pixel);
    final brightnessFactor = isSkin ? brightnessMultiplier * 0.92 : brightnessMultiplier;
    final saturationFactor = isSkin ? saturationMultiplier * 0.95 : saturationMultiplier;

    // Smart tone mapping on L channel (luminance)
    double enhancedL;
    if (lab[0] < 30) {
      // Shadows - stronger brightening
      enhancedL = lab[0] * (brightnessFactor * 1.1);
    } else if (lab[0] > 70) {
      // Highlights - gentler to avoid overexposure
      enhancedL = lab[0] * (brightnessFactor * 0.9);
    } else {
      // Midtones - normal brightening
      enhancedL = lab[0] * brightnessFactor;
    }
    enhancedL = enhancedL.clamp(0.0, 100.0);

    // Enhance chroma (saturation) in LAB space
    final enhancedA = lab[1] * saturationFactor;
    final enhancedB = lab[2] * saturationFactor;

    // Convert LAB → RGB
    final rgb = _labToRgb(enhancedL, enhancedA, enhancedB);

    return img.ColorRgb8(
      rgb[0].clamp(0, 255),
      rgb[1].clamp(0, 255),
      rgb[2].clamp(0, 255),
    );
  }

  /// GENTLER LAB enhancement - preserves natural colors better
  img.Color _enhancePixelLABGentle(
      img.Color pixel,
      double brightnessMultiplier,
      double saturationMultiplier,
      ) {
    // Convert RGB → LAB
    final lab = _rgbToLab(pixel.r.toInt(), pixel.g.toInt(), pixel.b.toInt());

    // Much gentler skin protection (barely reduce enhancement)
    final isSkin = _isSkinTone(pixel);
    final brightnessFactor = isSkin ? brightnessMultiplier * 0.98 : brightnessMultiplier;
    final saturationFactor = isSkin ? saturationMultiplier * 0.99 : saturationMultiplier;

    // Gentler tone mapping
    double enhancedL;
    if (lab[0] < 30) {
      // Shadows - moderate brightening
      enhancedL = lab[0] * (brightnessFactor * 1.05);
    } else if (lab[0] > 70) {
      // Highlights - very gentle
      enhancedL = lab[0] * (brightnessFactor * 0.95);
    } else {
      // Midtones - normal
      enhancedL = lab[0] * brightnessFactor;
    }
    enhancedL = enhancedL.clamp(0.0, 100.0);

    // Gentler saturation enhancement
    final enhancedA = lab[1] * saturationFactor;
    final enhancedB = lab[2] * saturationFactor;

    // Convert LAB → RGB
    final rgb = _labToRgb(enhancedL, enhancedA, enhancedB);

    return img.ColorRgb8(
      rgb[0].clamp(0, 255),
      rgb[1].clamp(0, 255),
      rgb[2].clamp(0, 255),
    );
  }

  /// Convert RGB to LAB color space
  List<double> _rgbToLab(int r, int g, int b) {
    // RGB → XYZ
    double rLinear = r / 255.0;
    double gLinear = g / 255.0;
    double bLinear = b / 255.0;

    // Apply gamma correction
    rLinear = rLinear > 0.04045 ? pow((rLinear + 0.055) / 1.055, 2.4).toDouble() : rLinear / 12.92;
    gLinear = gLinear > 0.04045 ? pow((gLinear + 0.055) / 1.055, 2.4).toDouble() : gLinear / 12.92;
    bLinear = bLinear > 0.04045 ? pow((bLinear + 0.055) / 1.055, 2.4).toDouble() : bLinear / 12.92;

    // Convert to XYZ (D65 illuminant)
    double x = rLinear * 0.4124 + gLinear * 0.3576 + bLinear * 0.1805;
    double y = rLinear * 0.2126 + gLinear * 0.7152 + bLinear * 0.0722;
    double z = rLinear * 0.0193 + gLinear * 0.1192 + bLinear * 0.9505;

    // Normalize for D65 white point
    x = x / 0.95047;
    y = y / 1.00000;
    z = z / 1.08883;

    // XYZ → LAB
    x = x > 0.008856 ? pow(x, 1.0 / 3.0).toDouble() : (7.787 * x) + (16.0 / 116.0);
    y = y > 0.008856 ? pow(y, 1.0 / 3.0).toDouble() : (7.787 * y) + (16.0 / 116.0);
    z = z > 0.008856 ? pow(z, 1.0 / 3.0).toDouble() : (7.787 * z) + (16.0 / 116.0);

    final l = (116.0 * y) - 16.0;
    final a = 500.0 * (x - y);
    final bLab = 200.0 * (y - z);

    return [l, a, bLab];
  }

  /// Convert LAB to RGB color space
  List<int> _labToRgb(double l, double a, double b) {
    // LAB → XYZ
    double y = (l + 16.0) / 116.0;
    double x = a / 500.0 + y;
    double z = y - b / 200.0;

    final x3 = x * x * x;
    final y3 = y * y * y;
    final z3 = z * z * z;

    x = x3 > 0.008856 ? x3 : (x - 16.0 / 116.0) / 7.787;
    y = y3 > 0.008856 ? y3 : (y - 16.0 / 116.0) / 7.787;
    z = z3 > 0.008856 ? z3 : (z - 16.0 / 116.0) / 7.787;

    // Denormalize for D65
    x *= 0.95047;
    y *= 1.00000;
    z *= 1.08883;

    // XYZ → RGB
    double r = x * 3.2406 + y * -1.5372 + z * -0.4986;
    double g = x * -0.9689 + y * 1.8758 + z * 0.0415;
    double bRgb = x * 0.0557 + y * -0.2040 + z * 1.0570;

    // Remove gamma correction
    r = r > 0.0031308 ? 1.055 * pow(r, 1.0 / 2.4) - 0.055 : 12.92 * r;
    g = g > 0.0031308 ? 1.055 * pow(g, 1.0 / 2.4) - 0.055 : 12.92 * g;
    bRgb = bRgb > 0.0031308 ? 1.055 * pow(bRgb, 1.0 / 2.4) - 0.055 : 12.92 * bRgb;

    return [
      (r * 255).round(),
      (g * 255).round(),
      (bRgb * 255).round(),
    ];
  }

  /// ========== SKIN TONE PROTECTION ==========

  /// Detect skin tones for protected enhancement
  bool _isSkinTone(img.Color pixel) {
    final r = pixel.r;
    final g = pixel.g;
    final b = pixel.b;

    // Skin tone detection algorithm
    if (r > 95 && g > 40 && b > 20 &&
        r > g && r > b &&
        (r - g).abs() > 15 &&
        r - b > 15) {
      return true;
    }
    return false;
  }

  /// ========== AUTO WHITE BALANCE ==========

  /// Check if white balance correction is needed
  bool _shouldApplyWhiteBalance(img.Image image) {
    // Calculate average color cast (excluding white background)
    double avgR = 0, avgG = 0, avgB = 0;
    int count = 0;

    // Sample only 10% of pixels for speed
    for (int y = 0; y < image.height; y += 3) {
      for (int x = 0; x < image.width; x += 3) {
        final pixel = image.getPixel(x, y);
        if (!_isWhiteBackground(pixel)) {
          avgR += pixel.r;
          avgG += pixel.g;
          avgB += pixel.b;
          count++;
        }
      }
    }

    if (count == 0) return false;

    avgR /= count;
    avgG /= count;
    avgB /= count;

    // Calculate color cast strength
    final grayPoint = (avgR + avgG + avgB) / 3;
    final rDiff = (avgR - grayPoint).abs();
    final gDiff = (avgG - grayPoint).abs();
    final bDiff = (avgB - grayPoint).abs();
    final maxDiff = [rDiff, gDiff, bDiff].reduce((a, b) => a > b ? a : b);

    // Only apply if color cast is significant (> 15 units)
    return maxDiff > 15;
  }

  /// Apply automatic white balance correction (VERY GENTLE)
  void _applyAutoWhiteBalance(img.Image image) {
    // Calculate average color cast (excluding white background)
    double avgR = 0, avgG = 0, avgB = 0;
    int count = 0;

    for (int y = 0; y < image.height; y++) {
      for (int x = 0; x < image.width; x++) {
        final pixel = image.getPixel(x, y);
        if (!_isWhiteBackground(pixel)) {
          avgR += pixel.r;
          avgG += pixel.g;
          avgB += pixel.b;
          count++;
        }
      }
    }

    if (count == 0) return;

    avgR /= count;
    avgG /= count;
    avgB /= count;

    // Calculate correction factors (gray world assumption)
    final grayPoint = (avgR + avgG + avgB) / 3;
    final rFactor = grayPoint / avgR;
    final gFactor = grayPoint / avgG;
    final bFactor = grayPoint / avgB;

    // Apply VERY gentle correction (25% strength instead of 50%)
    final rCorrection = 0.75 + (rFactor - 1.0) * 0.25;
    final gCorrection = 0.75 + (gFactor - 1.0) * 0.25;
    final bCorrection = 0.75 + (bFactor - 1.0) * 0.25;

    // Apply correction to all non-white pixels
    for (int y = 0; y < image.height; y++) {
      for (int x = 0; x < image.width; x++) {
        final pixel = image.getPixel(x, y);
        if (!_isWhiteBackground(pixel)) {
          final correctedR = (pixel.r * rCorrection).clamp(0, 255).round();
          final correctedG = (pixel.g * gCorrection).clamp(0, 255).round();
          final correctedB = (pixel.b * bCorrection).clamp(0, 255).round();
          image.setPixel(x, y, img.ColorRgb8(correctedR, correctedG, correctedB));
        }
      }
    }
  }
}
