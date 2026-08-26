"""Unit test cho src/anomaly/heuristics.py - dung time-series gia, khong phu thuoc video/
dataset that.

Kiem tra 2 truong hop co ban cho moi heuristic:
  - Chuoi/toc do on dinh (khong doi) -> khong duoc canh bao.
  - Chuoi co spike dot ngot / toc do vuot nguong -> phai phat hien dung.
"""

from src.anomaly.heuristics import detect_density_spikes, detect_dispersal_events


def test_constant_density_no_spike():
    timeseries = [(float(t), 10.0) for t in range(20)]
    events = detect_density_spikes(timeseries, window_seconds=3.0, spike_ratio=1.5)
    assert events == []


def test_density_spike_detected():
    # Mat do on dinh o 10, roi nhay vot len 30 (gap 3x) tu t=10 tro di
    timeseries = [(float(t), 10.0) for t in range(10)] + [(float(t), 30.0) for t in range(10, 20)]
    events = detect_density_spikes(timeseries, window_seconds=3.0, spike_ratio=1.5)

    assert len(events) > 0
    assert all(event_type == "density_spike" for _, event_type, _ in events)
    assert events[0][0] == 10.0


def test_constant_speed_no_dispersal_event():
    # Track di chuyen deu voi toc do thap (1 pixel/giay) -> khong vuot nguong
    tracks = {"1": [(float(t), float(t), 0.0) for t in range(10)]}
    events = detect_dispersal_events(tracks, window_seconds=3.0, speed_threshold=150.0)
    assert events == []


def test_dispersal_speed_detected():
    # Track dot ngot dich chuyen rat nhanh (200 pixel trong 1 giay) -> vuot nguong 150
    tracks = {"1": [(0.0, 0.0, 0.0), (1.0, 200.0, 0.0), (2.0, 205.0, 0.0)]}
    events = detect_dispersal_events(tracks, window_seconds=3.0, speed_threshold=150.0)

    assert len(events) > 0
    assert events[0][1] == "dispersal_speed"
