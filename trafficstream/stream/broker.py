"""Message transport.

The experiments use InMemoryBroker so a full replay is deterministic and runs
in one process. KafkaBroker has the same three methods, so the producer and
the processor can run as separate processes against a real broker
(docker-compose.yml starts one). Messages are plain dicts serialised as JSON.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict, deque


class InMemoryBroker:
    def __init__(self):
        self._topics: dict[str, deque] = defaultdict(deque)

    def publish(self, topic: str, msg: dict) -> None:
        self._topics[topic].append(msg)

    def poll(self, topic: str, max_messages: int = 100) -> list[dict]:
        q = self._topics[topic]
        out = []
        while q and len(out) < max_messages:
            out.append(q.popleft())
        return out

    def pending(self, topic: str) -> int:
        return len(self._topics[topic])

    def close(self) -> None:
        pass


class KafkaBroker:
    def __init__(self, bootstrap: str, group_id: str = "trafficstream"):
        from kafka import KafkaConsumer, KafkaProducer  # optional dependency

        self._bootstrap, self._group = bootstrap, group_id
        self._KafkaConsumer = KafkaConsumer
        self._producer = KafkaProducer(
            bootstrap_servers=bootstrap,
            value_serializer=lambda m: json.dumps(m).encode(),
            linger_ms=5,
        )
        self._consumers = {}

    def publish(self, topic: str, msg: dict) -> None:
        self._producer.send(topic, msg)

    def poll(self, topic: str, max_messages: int = 100) -> list[dict]:
        if topic not in self._consumers:
            self._consumers[topic] = self._KafkaConsumer(
                topic,
                bootstrap_servers=self._bootstrap,
                group_id=self._group,
                auto_offset_reset="earliest",
                value_deserializer=lambda b: json.loads(b.decode()),
            )
        batches = self._consumers[topic].poll(timeout_ms=500, max_records=max_messages)
        return [rec.value for recs in batches.values() for rec in recs]

    def close(self) -> None:
        self._producer.flush()
        self._producer.close()
        for c in self._consumers.values():
            c.close()


def make_broker():
    """Kafka if KAFKA_BOOTSTRAP is set, otherwise in-memory."""
    bootstrap = os.environ.get("KAFKA_BOOTSTRAP")
    return KafkaBroker(bootstrap) if bootstrap else InMemoryBroker()
