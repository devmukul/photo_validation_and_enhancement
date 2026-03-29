import 'package:flutter_test/flutter_test.dart';
import 'package:photo_validation_and_enhancement/photo_validation_and_enhancement.dart';

void main() {
  test('Service instantiation test', () {
    final qualityGate = ImageQualityGateService();
    expect(qualityGate, isNotNull);
  });
}
