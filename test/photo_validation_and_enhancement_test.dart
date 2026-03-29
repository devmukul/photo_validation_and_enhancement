import 'package:flutter_test/flutter_test.dart';

import 'package:photo_validation_and_enhancement/photo_validation_and_enhancement.dart';

void main() {
  test('adds one to input values', () {
    final calculator = Calculator();
    expect(calculator.addOne(2), 3);
    expect(calculator.addOne(-7), -6);
    expect(calculator.addOne(0), 1);
  });
}
