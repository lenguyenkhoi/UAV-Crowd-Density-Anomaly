"""Hướng dẫn tải dataset VisDrone-DET.

Script này KHÔNG tự động tải file dataset (dataset nặng, và link tải chính thức có thể
yêu cầu đăng ký / xác nhận thủ công qua Google Drive hoặc OneDrive tuỳ thời điểm). Thay vào
đó, script in ra nguồn chính thức, dung lượng ước tính, và các bước tải thủ công.

TODO(người dùng): Trước khi tải thật, hãy tự vào repo GitHub chính thức bên dưới để xác nhận
link tải hiện tại còn hoạt động — link có thể thay đổi theo thời gian.

Cách dùng:
    python scripts/download_visdrone.py --dry-run   # chỉ in thông tin, không tải
    python scripts/download_visdrone.py              # in hướng dẫn tải thủ công đầy đủ
"""

import argparse

OFFICIAL_REPO = "https://github.com/VisDrone/VisDrone-Dataset"

DATASET_INFO = """
=== VisDrone-DET ===
Nguồn chính thức : {repo}
Nội dung         : 8.629 anh (6.471 train / 548 val / 1.610 test-dev)
                   10 class: pedestrian, people, bicycle, car, van, truck,
                   tricycle, awning-tricycle, bus, motor
                   ~457.000 bounding box (annotation)
Dung luong uoc tinh: vai GB (tuy split tai ve) - XAC NHAN LAI TREN REPO CHINH THUC

Object trong VisDrone thuong rat nho va day dac do goc chup tu drone o do cao lon.
""".format(repo=OFFICIAL_REPO)

MANUAL_STEPS = """
=== Huong dan tai thu cong ===
1. Mo repo chinh thuc: {repo}
2. Trong README cua repo, tim muc lien ket toi VisDrone-DET2019 (Task 1: Object Detection
   in Images) - link co the tro toi Google Drive / OneDrive tuy thoi diem cap nhat.
3. Tai it nhat 2 file:
     - VisDrone2019-DET-train.zip
     - VisDrone2019-DET-val.zip
   (test-dev la optional, dung khi can danh gia tren tap test rieng)
4. Giai nen vao:
     data/raw/visdrone/VisDrone2019-DET-train/
     data/raw/visdrone/VisDrone2019-DET-val/
5. Sau khi tai xong, chay:
     python scripts/convert_visdrone_to_yolo.py --src data/raw/visdrone --dst data/processed/visdrone_yolo

LUU Y: Link tai co the doi theo thoi gian hoac yeu cau dang nhap Google/Microsoft.
Hay tu xac nhan lai link hien tai truoc khi tai, script nay khong embed link tai truc tiep
vi khong chac chan link con hoat dong.
""".format(repo=OFFICIAL_REPO)


def main() -> None:
    parser = argparse.ArgumentParser(description="Huong dan tai VisDrone-DET dataset")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chi in thong tin nguon/dung luong, khong in huong dan tai chi tiet",
    )
    args = parser.parse_args()

    print(DATASET_INFO)
    if args.dry_run:
        print("(--dry-run) Bo qua huong dan tai chi tiet. Chay lai khong co --dry-run de xem.")
        return

    print(MANUAL_STEPS)


if __name__ == "__main__":
    main()
