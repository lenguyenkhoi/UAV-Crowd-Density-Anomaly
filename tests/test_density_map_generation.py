"""Unit test cho scripts/generate_density_maps.py - dung du lieu gia nho, khong phu thuoc
dataset that.

Kiem tra invariant quan trong nhat: tong gia tri density map ~= so diem gan nhan hop le
(sai so nho do hieu ung Gaussian bi cat o vien anh)."""

import numpy as np

from scripts.generate_density_maps import load_points_from_annotation, points_to_density_map


def test_density_map_sum_equals_point_count_when_points_far_from_border():
    # Dat diem xa vien anh de Gaussian kernel khong bi cat -> tong phai xap xi = so diem
    points = [(50.0, 50.0), (60.0, 55.0), (40.0, 45.0)]
    density_map = points_to_density_map(points, img_h=100, img_w=100, sigma=2.0)

    assert density_map.shape == (100, 100)
    assert abs(density_map.sum() - len(points)) < 1e-2


def test_density_map_empty_points_returns_all_zero():
    density_map = points_to_density_map([], img_h=50, img_w=50, sigma=4.0)
    assert density_map.shape == (50, 50)
    assert density_map.sum() == 0.0


def test_density_map_ignores_out_of_bounds_points():
    # 1 diem hop le + 1 diem nam ngoai anh -> chi tinh diem hop le
    points = [(25.0, 25.0), (1000.0, 1000.0)]
    density_map = points_to_density_map(points, img_h=50, img_w=50, sigma=2.0)
    assert abs(density_map.sum() - 1.0) < 1e-2


def test_load_points_from_annotation(tmp_path):
    ann_path = tmp_path / "frame_001.txt"
    ann_path.write_text("10.5,20.0\n30,40\n\n50.2,60.1\n", encoding="utf-8")

    points = load_points_from_annotation(ann_path)

    assert points == [(10.5, 20.0), (30.0, 40.0), (50.2, 60.1)]
