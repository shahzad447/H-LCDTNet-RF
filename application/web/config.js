// Settings of Smart Disease Predictor - LC (research prototype application).
// Both models were trained only on the local tongue-image dataset (Faisalabad, Pakistan; dataset v2).
const CONFIG = {
  version: '1.1.0',
  name: 'Smart Disease Predictor - LC',
  models: {
    seg: 'models/tongueseg_mnv3.onnx',
    cls: 'models/hlcdtnet_lc.onnx',            // H-LCDTNet, 3 classes
    rfCnn: 'models/hlcdtnet_rf_cnn.onnx',      // H-LCDTNet-RF, CNN branch (image + 156 colour/texture descriptors)
    rfForest: 'models/hlcdtnet_rf_forest.json' // H-LCDTNet-RF, forest branch (3 x 500 trees on 60 descriptors) and fusion settings
  },
  defaultMode: 'rf',
  modes: {
    rf: { title: 'Healthy vs lung cancer', model: 'H-LCDTNet-RF', note: 'CNN branch + customised random forest, confidence-adaptive fusion' },
    three: { title: 'Healthy / lung patient / lung cancer', model: 'H-LCDTNet', note: 'three classes, two-step decision' },
  },
  segSize: 256,          // TongueSeg-MNv3 input (ordinary photos only)
  harmonSmall: 128,      // dataset-v2 harmonisation: tongue to 128 px ...
  harmonSize: 256,       // ... and back to 256 px, JPEG quality 80
  jpegQuality: 0.8,
  inputSize: 224,        // model input
  classes: ['Healthy', 'Lung patient', 'Lung cancer'],
  // 3-class rule of the H-LCDTNet notebook: healthy if P(healthy) >= 0.5; otherwise the lung type is named only when
  // its share of the unhealthy probability reaches tau, else "lung-related pattern not confirmed"
  healthyCut: 0.5,
  tau: 0.65,
  // photo quality checks (same as Smart Disease Predictor v1.0)
  quality: { minMean: 55, maxMean: 210, minTongueFrac: 0.02, maxTongueFrac: 0.75, minSharp: 25, maxEdgeFrac: 0.02 },
  messages: {
    notRead: 'The tongue could not be read properly from this photo.',
    notWhole: 'The whole tongue is not inside the photo. Keep the full tongue, from tip to sides, inside the picture.',
    lowQuality: 'Note: the photo did not pass the quality check, so this result is less reliable. A new clear photo of the whole tongue is recommended.',
  },
  verdicts: {
    healthy: {
      cls: 'low', label: 'Healthy tongue pattern',
      text: 'The tongue looks healthy. No lung-related signs were found.'
    },
    lung_patient: {
      cls: 'mod', label: 'Lung-related pattern',
      text: 'Tongue signs linked to lung disease were found. Please consult a doctor for a proper check-up.'
    },
    lung_cancer: {
      cls: 'high', label: 'Lung cancer group pattern',
      text: 'Lung cancer prediction is high. This is only a prediction from the tongue photo, so further medical tests are needed to confirm the disease. Please see a doctor soon.'
    },
    not_confirmed: {
      cls: 'mod', label: 'Not healthy · lung issue not confirmed',
      text: 'The tongue does not look healthy, but the signs do not clearly match a lung disease. It may be another health issue. A general medical check-up is recommended.'
    },
    rf_healthy: {
      cls: 'low', label: 'Healthy tongue pattern',
      text: 'The tongue looks closer to the healthy group than to the lung cancer group.'
    },
    rf_cancer: {
      cls: 'high', label: 'Lung cancer group pattern',
      text: 'The tongue looks closer to the lung cancer group. This is only a prediction from the tongue photo, so further medical tests are needed. Please see a doctor soon.'
    },
  },
};
