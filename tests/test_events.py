import unittest

from image_system.common.events import Event, EventValidationError
from image_system.common.topics import IMAGE_SUBMITTED


class EventTests(unittest.TestCase):
    def test_valid_event_round_trip(self) -> None:
        event = Event.new(
            topic=IMAGE_SUBMITTED,
            producer="upload-service",
            payload={"image_id": "img_1042", "path": "images/img_1042.jpg"},
        )

        rebuilt = Event.from_dict(event.to_dict())

        self.assertEqual(rebuilt, event)

    def test_rejects_unknown_topic(self) -> None:
        with self.assertRaises(EventValidationError):
            Event.new(topic="bad.topic", producer="upload-service", payload={"image_id": "img_1"})

    def test_rejects_non_dict_payload(self) -> None:
        with self.assertRaises(EventValidationError):
            Event.new(topic=IMAGE_SUBMITTED, producer="upload-service", payload=["not", "a", "dict"])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
