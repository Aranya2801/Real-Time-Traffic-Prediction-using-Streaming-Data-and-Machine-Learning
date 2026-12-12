from fastapi.testclient import TestClient

from trafficstream.api import create_app
from trafficstream.data import FLOW
from trafficstream.stream import StreamProcessor
from trafficstream.stream.replay import tick_message


def test_endpoints(data, profile, models):
    raw = data.values.copy()
    raw[data.missing, FLOW] = 0
    proc = StreamProcessor(models, profile, data.adj_in, data.adj_out, mode="bias")
    for s in range(300):
        proc.process(tick_message(s, data.timestamps[s], raw[s]))

    with TestClient(create_app(processor=proc)) as client:
        assert client.get("/health").json()["last_step"] == 299
        r = client.get("/forecast/2").json()
        assert set(r["forecast"]) == {"5min", "15min"}
        assert len(client.get("/forecast", params={"horizon": 3}).json()["flow"]) == data.num_nodes
        assert client.get("/forecast/999").status_code == 404
        assert client.get("/forecast", params={"horizon": 7}).status_code == 404
        s = client.get("/stats").json()
        assert s["mode"] == "bias" and s["horizons"]["1"]["mae_last_24h"] > 0
