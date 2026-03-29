import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';

class FaceAnalysis {
  final Face face;
  final double eulerY;
  final double eulerX;
  final double eulerZ;
  final bool isYawAcceptable;
  final bool isPitchAcceptable;
  final bool isRollAcceptable;
  final bool eyesVisible;
  final bool eyesOpen;
  final bool isCentered;
  final bool isGoodSize;
  final double qualityScore;

  FaceAnalysis({
    required this.face,
    required this.eulerY,
    required this.eulerX,
    required this.eulerZ,
    required this.isYawAcceptable,
    required this.isPitchAcceptable,
    required this.isRollAcceptable,
    required this.eyesVisible,
    required this.eyesOpen,
    required this.isCentered,
    required this.isGoodSize,
    required this.qualityScore,
  });
}