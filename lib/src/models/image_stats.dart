class ImageStats {
  final int averageLuminance;
  final int minLuminance;
  final int maxLuminance;
  final double contrast;
  final List<int> histogram;
  final bool isCameraImage;
  final double dynamicRange;
  final int shadowPixels;
  final int highlightPixels;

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