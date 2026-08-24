"""Hướng dẫn tải dataset DroneCrowd.

Script này KHÔNG tự động tải file dataset. In ra nguồn chính thức, phân biệt rõ bản
"challenge subset" (~1GB, dùng để dev/smoke-test) và bản "full" (lớn hơn nhiều), và các
bước tải thủ công.

TODO(người dùng): Xác nhận lại link tải hiện tại trên repo GitHub chính thức trước khi tải.

Cách dùng:
    python scripts/download_dronecrowd.py --dry-run   # chỉ in thông tin, không tải
    python scripts/download_dronecrowd.py              # in hướng dẫn tải thủ công đầy đủ
"""

import argparse

OFFICIAL_REPO = "https://github.com/VisDrone/DroneCrowd"

DATASET_INFO = """
=== DroneCrowd ===
Nguon chinh thuc : {repo}
Noi dung         : 112 video clip, 33.600 frame (1920x1080)
                   ~4,8 trieu diem dau nguoi duoc gan nhan

Co 2 ban:
  - "challenge subset" (khuyen nghi tai truoc de dev/smoke-test)
      ~1GB, 82 sequence train / 30 sequence test
  - "full version"
      lon hon nhieu (toan bo 112 clip) - CHI tai khi da can training that quy mo lon

Dung luong uoc tinh CAN XAC NHAN LAI TREN REPO CHINH THUC, co the thay doi theo thoi gian.
""".format(repo=OFFICIAL_REPO)

MANUAL_STEPS = """
=== Huong dan tai thu cong ===
1. Mo repo chinh thuc: {repo}
2. Doc README de tim link tai (thuong tro toi Google Drive / OneDrive / Baidu Pan tuy
   thoi diem cap nhat cua nhom tac gia).
3. KHUYEN NGHI: tai truoc ban "challenge subset" (~1GB, 82 sequence train / 30 sequence
   test) de lam dev/smoke-test truoc khi tai ban full.
4. Giai nen vao:
     data/raw/dronecrowd/<ten-sequence>/
5. Sau khi tai xong, chay:
     python scripts/generate_density_maps.py --src data/raw/dronecrowd --dst data/processed/dronecrowd_density

LUU Y: Mot so link co the yeu cau dang ky / xac nhan thu cong. Script nay khong embed
link tai truc tiep vi khong chac chan link con hoat dong - hay tu xac nhan tren repo
chinh thuc truoc khi tai that.
""".format(repo=OFFICIAL_REPO)


def main() -> None:
    parser = argparse.ArgumentParser(description="Huong dan tai DroneCrowd dataset")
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
