import unittest

from image_system.common.event_generator import EventGenerator


class EventGeneratorTests(unittest.TestCase):
    def test_generator_is_deterministic_with_same_seed(self) -> None:
        left = EventGenerator(seed=99)
        right = EventGenerator(seed=99)

        left_event = left.image_submitted()
        right_event = right.image_submitted()

        self.assertEqual(left_event.payload, right_event.payload)

    def test_generator_can_duplicate_and_replay(self) -> None:
        generator = EventGenerator(seed=530)
        event = generator.image_submitted("img_7777")

        duplicate = generator.duplicate_of(event)
        replayed = generator.replay([event])[0]

        self.assertEqual(duplicate.event_id, event.event_id)
        self.assertEqual(replayed.to_dict(), event.to_dict())

    def test_generator_can_create_malformed_fixture(self) -> None:
        generator = EventGenerator()
        event = generator.image_submitted("img_5000")

        malformed = generator.malformed_missing_payload(event)

        self.assertNotIn("payload", malformed)


if __name__ == "__main__":
    unittest.main()
