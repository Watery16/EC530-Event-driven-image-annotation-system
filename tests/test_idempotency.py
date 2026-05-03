import unittest

from image_system.common.idempotency import ProcessedEventTracker


class IdempotencyTests(unittest.TestCase):
    def test_tracker_only_processes_event_once(self) -> None:
        tracker = ProcessedEventTracker()

        self.assertTrue(tracker.should_process("evt_42"))
        self.assertFalse(tracker.should_process("evt_42"))


if __name__ == "__main__":
    unittest.main()
