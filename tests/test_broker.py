import unittest

from image_system.common.broker import InMemoryBroker
from image_system.common.events import Event, EventValidationError
from image_system.common.topics import IMAGE_SUBMITTED


class BrokerTests(unittest.TestCase):
    def test_in_memory_broker_delivers_to_subscriber(self) -> None:
        broker = InMemoryBroker()
        handled: list[str] = []

        def handler(event: Event) -> None:
            handled.append(event.payload["image_id"])

        broker.subscribe(IMAGE_SUBMITTED, handler)
        broker.publish(
            Event.new(
                topic=IMAGE_SUBMITTED,
                producer="upload-service",
                payload={"image_id": "img_2001", "path": "images/img_2001.jpg"},
            )
        )

        self.assertEqual(handled, ["img_2001"])

    def test_malformed_event_can_be_rejected_without_crashing(self) -> None:
        broker = InMemoryBroker()
        raw_event = {
            "event_id": "evt_1",
            "topic": IMAGE_SUBMITTED,
            "timestamp": "2026-04-07T14:33:00Z",
            "producer": "upload-service",
        }

        try:
            Event.from_dict(raw_event)
        except (EventValidationError, KeyError) as exc:
            broker.reject(raw_event, reason=str(exc))

        self.assertEqual(len(broker.dead_letters), 1)
        self.assertIn("payload", broker.dead_letters[0].reason)


if __name__ == "__main__":
    unittest.main()
