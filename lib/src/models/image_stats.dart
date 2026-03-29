/// Quantitative statistics about an image's luminance and color distribution.
class ImageStats {
  /// Average brightness of all pixels (0-255).
  final int averageLuminance;

  /// Brightness of the darkest pixel.
  final int minLuminance;

  /// Brightness of the brightest pixel.
  final int maxLuminance;

  /// Calculated contrast ratio.
  final double contrast;

  /// 256-bin luminance histogram.
  final List<int> histogram;

  /// Whether image originated from a camera sensor.
  final bool isCameraImage;

  /// Calculated dynamic range.
  final double dynamicRange;

  /// Count of pixels in shadow range.
  final int shadowPixels;

  /// Count of pixels in highlight range.
  final int highlightPixels;

  /// Creates [ImageStats] with provided luminance data.
  ImageStats({
    required this.averageLuminance,
    required this.minLuminance,
    required this.maxLuminance,
    required this.contrast,
    required this.histogram,
    this.isCameraImage = false,
    this.dynamicRange = 1.0,
    this.shadowPixels = 0,
    this.highlightPixels = 0,
  });
}