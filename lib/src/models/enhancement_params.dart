/// Parameters used to drive image enhancement logic (brightness, saturation, and filters).
class EnhancementParams {
  /// Multiplier for image brightness.
  final double brightnessMultiplier;

  /// Multiplier for image color saturation.
  final double saturationMultiplier;

  /// Whether to apply histogram equalization for contrast.
  final bool applyHistogramEqualization;

  /// Whether to apply noise reduction filters.
  final bool applyNoiseReduction;

  /// Whether to apply sharpening filters.
  final bool applySharpening;

  /// Creates [EnhancementParams] with specified multipliers and flags.
  EnhancementParams({
    required this.brightnessMultiplier,
    required this.saturationMultiplier,
    required this.applyHistogramEqualization,
    required this.applyNoiseReduction,
    required this.applySharpening,
  });
}