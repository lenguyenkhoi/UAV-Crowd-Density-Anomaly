"""Phat hien bat thuong (anomaly) tu 2 time-series: mat do dam dong theo thoi gian (tu
src/density/infer_video.py) va toc do di chuyen theo thoi gian (tu track_id trajectory,
src/tracking/track_video.py). Ap dung rule-based heuristic don gian - so sanh gia tri/toc
do trong 1 cua so truot voi nguong doc tu configs/anomaly_heuristics.yaml.

QUAN TRONG: day la heuristic don gian de demo/hoc tap, KHONG phai model da huan luyen va
validate tren dataset gan nhan that - vi hien chua co dataset public du chuan cho bai toan
"phat hien bat thuong dam dong tu goc nhin drone" nhu VisDrone/DroneCrowd cho detection/
density. Nguong trong config la PLACEHOLDER, phai calibrate lai bang du lieu/video that
truoc khi dung cho bat ky ket luan nao.

Cach dung:
    python -m src.anomaly.heuristics --config configs/anomaly_heuristics.yaml
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple


def load_config(config_path: Path) -> dict:
    import yaml

    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_density_timeseries(csv_path: Path) -> List[Tuple[float, float]]:
    """Doc file .csv (frame_idx, timestamp, estimated_count) -> list (timestamp, count)
    sap xep theo thoi gian tang dan."""
    rows = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append((float(row["timestamp"]), float(row["estimated_count"])))
    rows.sort(key=lambda r: r[0])
    return rows


def load_trajectories(csv_path: Path) -> dict:
    """Doc file .csv (track_id, frame_idx, timestamp, x_center, y_center, ...) -> dict
    track_id -> list (timestamp, x_center, y_center) sap xep theo thoi gian tang dan."""
    tracks = defaultdict(list)
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tracks[row["track_id"]].append(
                (float(row["timestamp"]), float(row["x_center"]), float(row["y_center"]))
            )
    for track_id in tracks:
        tracks[track_id].sort(key=lambda r: r[0])
    return tracks


def detect_density_spikes(
    timeseries: List[Tuple[float, float]], window_seconds: float, spike_ratio: float
) -> List[Tuple[float, str, float]]:
    """Voi moi timestamp t, so sanh estimated_count(t) voi estimated_count o dau cua so
    truot [t - window_seconds, t]. Neu ty le >= spike_ratio -> sinh 1 event.

    Tra ve: list (timestamp, "density_spike", ratio_do_duoc), sap xep theo thoi gian.
    """
    events = []
    window: List[Tuple[float, float]] = []
    for t, count in timeseries:
        window.append((t, count))
        while window and window[0][0] < t - window_seconds:
            window.pop(0)

        baseline_count = window[0][1]
        if baseline_count > 0:
            ratio = count / baseline_count
            if ratio >= spike_ratio:
                events.append((t, "density_spike", ratio))
    return events


def compute_average_speed_per_window(tracks: dict, window_seconds: float) -> List[Tuple[float, float]]:
    """Tinh toc do di chuyen trung binh (pixel/giay) cua tat ca track, gop theo cua so
    truot ket thuc tai moi timestamp co quan sat.

    Toc do 1 quan sat = khoang cach Euclid giua 2 lan quan sat lien tiep cua CUNG 1 track,
    chia cho khoang cach thoi gian giua chung. Tra ve: list (timestamp, avg_speed) sap xep
    theo thoi gian.
    """
    speed_samples: List[Tuple[float, float]] = []
    for points in tracks.values():
        for (t0, x0, y0), (t1, x1, y1) in zip(points, points[1:]):
            dt = t1 - t0
            if dt <= 0:
                continue
            dist = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
            speed_samples.append((t1, dist / dt))

    speed_samples.sort(key=lambda s: s[0])

    result = []
    window: List[Tuple[float, float]] = []
    for t, speed in speed_samples:
        window.append((t, speed))
        while window and window[0][0] < t - window_seconds:
            window.pop(0)
        avg_speed = sum(s for _, s in window) / len(window)
        result.append((t, avg_speed))
    return result


def detect_dispersal_events(
    tracks: dict, window_seconds: float, speed_threshold: float
) -> List[Tuple[float, str, float]]:
    """Sinh event khi toc do di chuyen trung binh (trong cua so truot) vuot nguong."""
    events = []
    for t, avg_speed in compute_average_speed_per_window(tracks, window_seconds):
        if avg_speed > speed_threshold:
            events.append((t, "dispersal_speed", avg_speed))
    return events


def run_heuristics(cfg: dict) -> List[Tuple[float, str, float]]:
    window_seconds = float(cfg["window_seconds"])
    events: List[Tuple[float, str, float]] = []

    density_path = Path(cfg["density_timeseries"])
    if density_path.exists():
        timeseries = load_density_timeseries(density_path)
        events += detect_density_spikes(timeseries, window_seconds, float(cfg["density_spike_ratio"]))
    else:
        print(f"[WARN] Khong tim thay density time-series: {density_path}, bo qua heuristic density_spike.")

    trajectory_path = Path(cfg["trajectory_input"])
    if trajectory_path.exists():
        tracks = load_trajectories(trajectory_path)
        events += detect_dispersal_events(tracks, window_seconds, float(cfg["dispersal_speed_threshold"]))
    else:
        print(f"[WARN] Khong tim thay trajectory: {trajectory_path}, bo qua heuristic dispersal_speed.")

    events.sort(key=lambda e: e[0])
    return events


def save_event_log(events: List[Tuple[float, str, float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "event_type", "measured_value"])
        for t, event_type, value in events:
            writer.writerow([f"{t:.3f}", event_type, f"{value:.3f}"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Phat hien bat thuong tu time-series mat do + trajectory")
    parser.add_argument("--config", type=Path, required=True, help="Duong dan file config YAML")
    args = parser.parse_args()

    cfg = load_config(args.config)
    events = run_heuristics(cfg)

    out_path = Path(cfg["event_log_output"])
    save_event_log(events, out_path)

    print(f"[RESULT] Phat hien {len(events)} event bat thuong (nghi ngo, chua verify).")
    for t, event_type, value in events[:20]:
        print(f"  t={t:.2f}s  {event_type}  value={value:.2f}")
    print(f"[OK] Event log: {out_path}")


if __name__ == "__main__":
    main()
