"""Unit test cho scripts/convert_visdrone_to_yolo.py - dung du lieu gia nho, khong phu
thuoc dataset that."""

from scripts.convert_visdrone_to_yolo import convert_annotation_file, convert_line


def test_convert_line_basic():
    # bbox_left=100, bbox_top=50, w=20, h=40, score=1, category=1 (pedestrian) -> class 0
    line = "100,50,20,40,1,1,0,0"
    result = convert_line(line, img_w=1000, img_h=500)

    assert result is not None
    cls, xc, yc, w, h = result
    assert cls == 0
    assert xc == (100 + 20 / 2) / 1000
    assert yc == (50 + 40 / 2) / 500
    assert w == 20 / 1000
    assert h == 40 / 500


def test_convert_line_ignored_region_is_skipped():
    # category=0 -> "ignored regions", phai bi bo qua
    line = "0,0,100,100,0,0,0,0"
    assert convert_line(line, img_w=1000, img_h=500) is None


def test_convert_line_others_category_is_skipped():
    # category=11 -> "others", phai bi bo qua
    line = "10,10,10,10,1,11,0,0"
    assert convert_line(line, img_w=1000, img_h=500) is None


def test_convert_line_empty_string_returns_none():
    assert convert_line("", img_w=1000, img_h=500) is None
    assert convert_line("   ", img_w=1000, img_h=500) is None


def test_convert_annotation_file(tmp_path):
    ann_content = (
        "100,50,20,40,1,1,0,0\n"  # pedestrian -> class 0
        "0,0,100,100,0,0,0,0\n"  # ignored region -> skip
        "200,100,30,30,1,4,0,0\n"  # van -> class 3
    )
    ann_path = tmp_path / "sample.txt"
    ann_path.write_text(ann_content, encoding="utf-8")

    yolo_lines = convert_annotation_file(ann_path, img_w=1000, img_h=500)

    assert len(yolo_lines) == 2
    assert yolo_lines[0].startswith("0 ")
    assert yolo_lines[1].startswith("3 ")

    for line in yolo_lines:
        parts = line.split()
        assert len(parts) == 5
        cls = int(parts[0])
        coords = [float(p) for p in parts[1:]]
        assert 0 <= cls <= 9
        assert all(0.0 <= c <= 1.0 for c in coords)
