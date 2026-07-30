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
    def test_active_student_profile_model_input_shape(self):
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

        self.assertEqual(list(tensor.shape), [1, profile.seq_len, 3, profile.input_size, profile.input_size])
        self.assertTrue(np.isfinite(tensor.numpy()).all())

    @unittest.skipUnless(HAS_PREPROCESS_DEPS, f"preprocess deps unavailable: {PREPROCESS_IMPORT_ERROR}")
    def test_blank_frame_returns_no_face(self):
        profile = get_default_profile()
        preprocessor = RealtimePreprocessor(profile)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)

        result = preprocessor.process(frame)

        self.assertFalse(result.face_detected)
        self.assertEqual(result.sequence_length, 0)


    @unittest.skipUnless(HAS_PREPROCESS_DEPS, f"preprocess deps unavailable: {PREPROCESS_IMPORT_ERROR}")
    def test_sampling_interval_does_not_append_or_infer(self):
        profile = get_default_profile()
        preprocessor = RealtimePreprocessor(profile)

        def make_record(_frame, timestamp):
            record = _record_factory("test", preprocessor.frame_index, timestamp, preprocessor.frame_index)
            record.face_image = np.full((profile.input_size, profile.input_size, 3), 128, dtype=np.uint8)
            record.detect_confidence = 1.0
            return record

        preprocessor._detect_face = make_record
        frame = np.zeros((240, 320, 3), dtype=np.uint8)

        first = preprocessor.process(frame, captured_at=0.0)
        second = preprocessor.process(frame, captured_at=0.01)

        self.assertTrue(first.frame_appended)
        self.assertFalse(second.frame_appended)
        self.assertFalse(second.inference_due)
        self.assertEqual(second.rejection_reason, "sampling_interval")
        self.assertEqual(second.sequence_length, 1)

    @unittest.skipUnless(HAS_PREPROCESS_DEPS, f"preprocess deps unavailable: {PREPROCESS_IMPORT_ERROR}")
    def test_hard_invalid_frame_is_not_appended(self):
        profile = get_default_profile()
        preprocessor = RealtimePreprocessor(profile)

        def make_invalid_record(_frame, timestamp):
            record = _record_factory("test", preprocessor.frame_index, timestamp, preprocessor.frame_index)
            record.face_image = np.full((profile.input_size, profile.input_size, 3), 128, dtype=np.uint8)
            record.detect_confidence = 1.0
            record.hard_invalid = True
            return record

        preprocessor._detect_face = make_invalid_record
        result = preprocessor.process(np.zeros((240, 320, 3), dtype=np.uint8), captured_at=0.0)

        self.assertFalse(result.frame_accepted)
        self.assertFalse(result.frame_appended)
        self.assertFalse(result.inference_due)
        self.assertEqual(result.rejection_reason, "quality_rejected")
        self.assertEqual(result.sequence_length, 0)

    @unittest.skipUnless(HAS_PREPROCESS_DEPS, f"preprocess deps unavailable: {PREPROCESS_IMPORT_ERROR}")
    def test_inference_occurs_only_on_newly_accepted_full_sequence(self):
        profile = get_default_profile()
        preprocessor = RealtimePreprocessor(profile)

        def make_record(_frame, timestamp):
            value = 100 + (preprocessor.frame_index % 20)
            record = _record_factory("test", preprocessor.frame_index, timestamp, preprocessor.frame_index)
            record.face_image = np.full((profile.input_size, profile.input_size, 3), value, dtype=np.uint8)
            record.detect_confidence = 1.0
            return record

        preprocessor._detect_face = make_record
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        result = None
        for index in range(profile.seq_len):
            result = preprocessor.process(frame, captured_at=float(index))

        self.assertIsNotNone(result)
        self.assertTrue(result.sequence_ready)
        self.assertTrue(result.sequence_accepted)
        self.assertTrue(result.inference_due)
        self.assertIsNotNone(result.model_input)

        repeated = preprocessor.process(frame, captured_at=float(profile.seq_len - 1) + 0.01)
        self.assertFalse(repeated.frame_appended)
        self.assertFalse(repeated.inference_due)
        self.assertIsNone(repeated.model_input)

    @unittest.skipUnless(HAS_PREPROCESS_DEPS, f"preprocess deps unavailable: {PREPROCESS_IMPORT_ERROR}")
    def test_reset_clears_realtime_state(self):
        profile = get_default_profile()
        preprocessor = RealtimePreprocessor(profile)
        record = _record_factory("test", 0, 0.0, 0)
        record.face_image = np.full((profile.input_size, profile.input_size, 3), 128, dtype=np.uint8)
        preprocessor.records.append(record)
        preprocessor.last_selected_record = record
        preprocessor.last_model_sample_ts = 1.0
        preprocessor.frame_index = 9

        preprocessor.reset()

        self.assertEqual(len(preprocessor.records), 0)
        self.assertIsNone(preprocessor.last_selected_record)
        self.assertIsNone(preprocessor.last_model_sample_ts)
        self.assertEqual(preprocessor.frame_index, 0)

    def test_missing_checkpoint_adapter_is_non_fatal(self):
        profile = replace(get_default_profile(), checkpoint_path=None)
        adapter = create_model_adapter(profile)

        result = adapter.predict(None)

        self.assertFalse(result.model_loaded)
        self.assertEqual(result.model_status, "missing_checkpoint")
        self.assertIsNone(result.score)


if __name__ == "__main__":
    unittest.main()
