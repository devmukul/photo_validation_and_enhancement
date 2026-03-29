class EnhancementParams {
  final double brightnessMultiplier;
  final double saturationMultiplier;
  final bool applyHistogramEqualization;
  final bool applyNoiseReduction;
  final bool applySharpening;

  EnhancementParams({
    required this.brightnessMultiplier,
    required this.saturationMultiplier,
    required this.applyHistogramEqualization,
    required this.applyNoiseReduction,
    required this.applySharpening,
  });
}