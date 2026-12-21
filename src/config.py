"""Cấu hình trung tâm cho pipeline thu thập & xử lý dữ liệu BĐS TP. HCM (cũ) 2026."""

from __future__ import annotations

import re
from pathlib import Path

# Đường dẫn chuẩn của dự án (tính từ thư mục gốc repo)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_HTML_DIR = DATA_DIR / "raw_html"
MANIFEST_PATH = RAW_HTML_DIR / "manifest.csv"
RAW_CSV_PATH = DATA_DIR / "hcm_housing_2026_raw.csv"
CLEAN_CSV_PATH = DATA_DIR / "hcm_housing_2026_clean.csv"
OUTLIERS_CSV_PATH = DATA_DIR / "outliers_review.csv"
FUNNEL_JSON_PATH = DATA_DIR / "data_funnel.json"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

# 22 quận/huyện/TP thuộc TP. HCM (cũ) đã kiểm chứng HTTP 200 trên batdongsan.vn
# Cấu trúc: (District, Zone, Base URL)
DISTRICTS: list[tuple[str, str, str]] = [
    # Trung tâm (7)
    ("Quận 1", "Trung tâm", "https://batdongsan.vn/ban-nha-quan-1-ho-chi-minh"),
    ("Quận 3", "Trung tâm", "https://batdongsan.vn/ban-nha-quan-3-ho-chi-minh"),
    ("Quận 4", "Trung tâm", "https://batdongsan.vn/ban-nha-quan-4-ho-chi-minh"),
    ("Quận 5", "Trung tâm", "https://batdongsan.vn/ban-nha-quan-5-ho-chi-minh"),
    ("Quận 10", "Trung tâm", "https://batdongsan.vn/ban-nha-quan-10-ho-chi-minh"),
    ("Phú Nhuận", "Trung tâm", "https://batdongsan.vn/ban-nha-phu-nhuan-ho-chi-minh"),
    ("Bình Thạnh", "Trung tâm", "https://batdongsan.vn/ban-nha-binh-thanh-ho-chi-minh"),
    # Cận trung tâm (7)
    ("Quận 6", "Cận trung tâm", "https://batdongsan.vn/ban-nha-quan-6-ho-chi-minh"),
    ("Quận 7", "Cận trung tâm", "https://batdongsan.vn/ban-nha-quan-7-ho-chi-minh"),
    ("Quận 8", "Cận trung tâm", "https://batdongsan.vn/ban-nha-quan-8-ho-chi-minh"),
    ("Quận 11", "Cận trung tâm", "https://batdongsan.vn/ban-nha-quan-11-ho-chi-minh"),
    ("Tân Bình", "Cận trung tâm", "https://batdongsan.vn/ban-nha-tan-binh-ho-chi-minh"),
    ("Tân Phú", "Cận trung tâm", "https://batdongsan.vn/ban-nha-tan-phu-ho-chi-minh"),
    ("Gò Vấp", "Cận trung tâm", "https://batdongsan.vn/ban-nha-go-vap-ho-chi-minh"),
    # Vùng ven nội thành & TP. Thủ Đức (3)
    ("Quận 12", "Vùng ven nội thành", "https://batdongsan.vn/ban-nha-quan-12-ho-chi-minh"),
    ("Bình Tân", "Vùng ven nội thành", "https://batdongsan.vn/ban-nha-binh-tan-ho-chi-minh"),
    ("TP. Thủ Đức", "Vùng ven nội thành", "https://batdongsan.vn/ban-nha-thu-duc-ho-chi-minh"),
    # Ngoại thành (5)
    ("Bình Chánh", "Ngoại thành", "https://batdongsan.vn/ban-nha-binh-chanh-ho-chi-minh"),
    ("Nhà Bè", "Ngoại thành", "https://batdongsan.vn/ban-nha-nha-be-ho-chi-minh"),
    ("Hóc Môn", "Ngoại thành", "https://batdongsan.vn/ban-nha-hoc-mon-ho-chi-minh"),
    ("Củ Chi", "Ngoại thành", "https://batdongsan.vn/ban-nha-cu-chi-ho-chi-minh"),
    ("Cần Giờ", "Ngoại thành", "https://batdongsan.vn/ban-nha-can-gio-ho-chi-minh"),
]

# 12 cột schema gốc (vietnam-housing-dataset-2024) + 9 cột bổ sung
RAW_COLUMNS: list[str] = [
    "Address",
    "District",
    "Zone",
    "Area",
    "Frontage",
    "Length",
    "Access Road",
    "Road_Type",
    "House Direction",
    "Balcony Direction",
    "Floors",
    "Bedrooms",
    "Bathrooms",
    "Has_Elevator",
    "Legal Status",
    "Furniture State",
    "Price",
    "Is_Boarding_House",
    "Post_Date",
    "Title",
    "URL",
]

MANIFEST_COLUMNS: list[str] = [
    "listing_id",
    "district",
    "zone",
    "url",
    "html_path",
    "fetched_at",
    "status_code",
]

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
}

DETAIL_URL_RE = re.compile(r"^https://batdongsan\.vn/[^?#]+-(r\d+)/?$")
NOISE_KEYWORDS_RE = re.compile(
    r"(?:ở\s*ghép|pass\s*(?:phòng|slot)|tìm\s*người\s*ở|cho\s*thuê\s*phòng|"
    r"cần\s*thuê|sang\s*nhượng\s*mặt\s*bằng)",
    re.IGNORECASE,
)
BOARDING_HOUSE_RE = re.compile(
    r"(?:dãy\s*trọ|nhà\s*trọ|phòng\s*trọ|\bchdv\b|căn\s*hộ\s*dịch\s*vụ)",
    re.IGNORECASE,
)

# Thứ tự hiển thị Zone chuẩn khi trực quan hóa
ZONE_ORDER: list[str] = [
    "Trung tâm",
    "Cận trung tâm",
    "Vùng ven nội thành",
    "Ngoại thành",
]
