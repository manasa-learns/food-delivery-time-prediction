import pytest

import model
from app import create_app


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    return create_app(tmp_path_factory.mktemp("m") / "model.joblib").test_client()


def order(**change):
    data = {k: v[4] for k, v in model.NUMERIC.items()}
    data.update({k: v[2] for k, v in model.CATEGORICAL.items()})
    return data | change


def test_distance_is_in_kilometres():
    assert model.distance_km(12.0, 77.0, 13.0, 77.0) == pytest.approx(111.2, abs=0.1)
    assert model.load_data()[0].distance_km.between(0, model.MAX_KM).all()


def test_predict(client):
    body = client.post("/predict", json=order()).get_json()
    assert body["low"] <= body["minutes"] <= body["high"]


def test_jam_is_slower_than_low_traffic(client):
    minutes = lambda t: client.post("/predict", json=order(traffic=t)).get_json()["minutes"]
    assert minutes("Jam") > minutes("Low")


@pytest.mark.parametrize("change", [{"age": "x"}, {"rating": 9}, {"traffic": "Bad"},
                                    {"customer_lat": 28.6}, {"hour": "nan"}])
def test_bad_input(client, change):
    assert client.post("/predict", json=order(**change)).status_code == 400


def test_pages(client):
    assert client.get("/").status_code == 200
    assert b"About" in client.post("/", data=order()).data
    assert client.post("/", data={}).status_code == 400
    assert client.post("/predict", data="junk").status_code == 400
