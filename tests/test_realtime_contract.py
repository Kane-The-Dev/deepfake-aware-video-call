import unittest
from dataclasses import replace

import numpy as np

from realtime.models import create_model_adapter
from realtime.profiles import get_default_profile

try:
    from realtime.preprocess import RealtimePreprocessor, _record_factory

    HAS_PREPROCESS_DEPS = True
    PREPROCESS_IMPORT_ERROR = None
except ImportError as exc:
    HAS_PREPROCESS_DEPS = False
    PREPROCESS_IMPORT_ERROR = exc


class RealtimeContractTests(unittest.TestCase):
    @unittest.skipUnless(HAS_PREPROCESS_DEPS, f"preprocess deps unavailable: {PREPROCESS_IMPORT_ERROR}")
    def test_teacher_profile_model_input_shape(self):
        profile = get_default_profile()
        preprocessor = RealtimePreprocessor(profile)
        for index in range(profile.seq_len):
            record = _record_factory("test", index, float(index), index)
            record.face_image = np.full(
                (profile.input_size, profile.input_size, 3),
                fill_value=128,
                dtype=np.uint8,
            )
            record.quality_score = 1.0
            record.motion_score = 0.01
            record.ssim_to_prev_selected = 0.98 if index else None
            preprocessor.records.append(record)

        tensor = preprocessor._make_model_input()

        self.assertEqual(list(tensor.shape), [1, profile.seq_len, 3, 300, 300])
        self.assertTrue(np.isfinite(tensor.numpy()).all())

    @unittest.skipUnless(HAS_PREPROCESS_DEPS, f"preprocess deps unavailable: {PREPROCESS_IMPORT_ERROR}")
    def test_blank_frame_returns_no_face(self):
        profile = get_default_profile()
        preprocessor = RealtimePreprocessor(profile)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)

        result = preprocessor.process(frame)

        self.assertFalse(result.face_detected)
        self.assertEqual(result.sequence_length, 0)

    def test_missing_checkpoint_adapter_is_non_fatal(self):
        profile = replace(get_default_profile(), checkpoint_path=None)
        adapter = create_model_adapter(profile)

        result = adapter.predict(None)

        self.assertFalse(result.model_loaded)
        self.assertEqual(result.model_status, "missing_checkpoint")
        self.assertIsNone(result.score)


if __name__ == "__main__":
    unittest.main()
