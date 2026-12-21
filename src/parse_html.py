"""[SILVER] Parse offline các file HTML trong data/raw_html/ sang CSV cho pandas.

Chạy hoàn toàn offline (không gửi request mạng), mất khoảng 2–4 giây cho ~640 file.
Nếu sau này muốn đổi regex hay trích thêm cột, chỉ cần chạy lại script này.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from bs4 import BeautifulSoup, NavigableString

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import (  # noqa: E402
    BOARDING_HOUSE_RE,
    MANIFEST_PATH,
    NOISE_KEYWORDS_RE,
    PROJECT_ROOT,
    RAW_COLUMNS,
    RAW_CSV_PATH,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def clean_text(value: str | None) -> str:
    """Chuẩn hóa khoảng trắng trong chuỗi văn bản."""
    if not value:
        return ""
    return re.sub(r"\s+", " ", value).strip()


def parse_first_float(value: Any) -> float | None:
    """Tách số thực đầu tiên từ chuỗi (vd: '208 m²' -> 208.0)."""
    if value is None:
        return None
    m = re.search(r"(\d+(?:[.,]\d+)?)", str(value))
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", "."))
    except ValueError:
        return None


def map_label_to_column(label: str) -> str | None:
    """Ánh xạ nhãn tiếng Việt từ .box-characteristics sang tên cột schema."""
    norm = clean_text(label).lower()
    if "diện tích" in norm:
        return "Area"
    if "mức giá" in norm or norm == "giá":
        return "Price"
    if "mặt tiền" in norm:
        return "Frontage"
    if "đường vào" in norm or "độ rộng" in norm or "lộ giới" in norm:
        return "Access Road"
    if "hướng nhà" in norm:
        return "House Direction"
    if "hướng ban công" in norm:
        return "Balcony Direction"
    if "số tầng" in norm:
        return "Floors"
    if "phòng ngủ" in norm:
        return "Bedrooms"
    if "toilet" in norm or "wc" in norm or "vệ sinh" in norm or "phòng tắm" in norm:
        return "Bathrooms"
    if "pháp lý" in norm:
        return "Legal Status"
    if "nội thất" in norm:
        return "Furniture State"
    return None


def extract_address(soup: BeautifulSoup, district_name: str) -> str:
    """Lấy địa chỉ từ khối .footer dưới <h1> và đảm bảo có Quận + TP. HCM."""
    h1 = soup.find("h1")
    raw_addr = ""
    if h1:
        footer = h1.find_next("div", class_="footer")
        if footer:
            parts: list[str] = []
            for child in footer.children:
                if isinstance(child, NavigableString):
                    txt = clean_text(str(child))
                    if txt:
                        parts.append(txt)
                elif getattr(child, "name", None) == "div" and "box" in (child.get("class") or []):
                    break
            raw_addr = clean_text(" ".join(parts)).strip(" ,;-")

    if not raw_addr:
        return f"{district_name}, TP. HCM"

    lower_addr = raw_addr.lower()
    district_key = district_name.lower().replace("tp. ", "")
    if district_key not in lower_addr:
        raw_addr = f"{raw_addr}, {district_name}"
    if "hcm" not in lower_addr and "hồ chí minh" not in lower_addr:
        raw_addr = f"{raw_addr}, TP. HCM"
    return raw_addr


def extract_post_date(soup: BeautifulSoup) -> str | None:
    """Trích xuất ngày đăng (YYYY-MM-DD) từ JSON-LD với regex fallback."""
    for script in soup.find_all("script", type="application/ld+json"):
        raw = script.string or script.get_text()
        if not raw:
            continue
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                dt = data.get("@datePublished") or data.get("datePublished") or data.get("@dateModified")
                if isinstance(dt, str) and len(dt) >= 10:
                    return dt[:10]
        except json.JSONDecodeError:
            pass
        m = re.search(
            r'"@?date(?:Published|Modified)"\s*:\s*"(\d{4}-\d{2}-\d{2})',
            raw,
            re.IGNORECASE,
        )
        if m:
            return m.group(1)
    m = re.search(r'"@?datePublished"\s*:\s*"(\d{4}-\d{2}-\d{2})', str(soup), re.IGNORECASE)
    return m.group(1) if m else None


def extract_description(soup: BeautifulSoup) -> str:
    """Lấy nội dung mô tả đầy đủ (#more1 ưu tiên, fallback sang #more)."""
    desc_node = soup.find(id="more1") or soup.find(id="more")
    return clean_text(desc_node.get_text(" ", strip=True)) if desc_node else ""


def _fix_dimension_pair(w: float, l: float, area: float | None) -> tuple[float, float] | None:
    """Kiểm chứng W x L với Area để sửa lỗi thiếu dấu chấm (vd: 48x17 -> 4.8x17)."""
    if w <= 0 or l <= 0:
        return None
    if area and area > 0:
        ratio = (w * l) / area
        if 7.0 <= ratio <= 14.0 and w >= 15:
            w = round(w / 10.0, 2)
        elif 70.0 <= ratio <= 140.0 and w >= 20 and l >= 20:
            w = round(w / 10.0, 2)
            l = round(l / 10.0, 2)
    if 1.8 <= w <= 50.0 and 3.0 <= l <= 100.0:
        return (w, l)
    return None


def extract_dimensions(text: str, area_val: float | None) -> tuple[float | None, float | None]:
    """Bắt chiều ngang (Frontage) và chiều dài (Length) từ tiêu đề/mô tả."""
    lower = text.lower()

    m_explicit = re.search(
        r"ngang\s*(?:khủng|rộng)?\s*(\d+(?:[.,]\d+)?)\s*m?\s*"
        r"(?:x|dài|,|\s)\s*(?:dài\s*)?(\d+(?:[.,]\d+)?)\s*m\b",
        lower,
    )
    if m_explicit:
        w = float(m_explicit.group(1).replace(",", "."))
        l = float(m_explicit.group(2).replace(",", "."))
        fixed = _fix_dimension_pair(w, l, area_val)
        if fixed:
            return fixed

    m_wxl = re.search(r"\b(\d+(?:[.,]\d+)?)\s*x\s*(\d+(?:[.,]\d+)?)\s*m?\b", lower)
    if m_wxl:
        w = float(m_wxl.group(1).replace(",", "."))
        l = float(m_wxl.group(2).replace(",", "."))
        fixed = _fix_dimension_pair(w, l, area_val)
        if fixed:
            return fixed

    m_w = re.search(
        r"(?:ngang|mặt tiền|mt)\s*(?:khủng|rộng)?\s*(\d+(?:[.,]\d+)?)\s*m\b",
        lower,
    )
    if m_w:
        w = float(m_w.group(1).replace(",", "."))
        if 1.8 <= w <= 50.0:
            return (w, None)

    return (None, None)


def classify_road_type(text: str, access_road_val: float | None) -> str:
    """Phân loại đường/hẻm (Mặt tiền / Hẻm xe hơi / Hẻm nhỏ / Unknown)."""
    lower = text.lower()
    if re.search(r"mặt\s*tiền\s*(?!hẻm)(?:đường|kinh\s*doanh|kd|lớn|\d)", lower):
        return "Mặt tiền"
    if re.search(r"\b(?:hxh|hxt|hẻm\s*xe\s*hơi|hẻm\s*ô\s*tô|hẻm\s*xe\s*tải|đường\s*xe\s*hơi)\b", lower):
        return "Hẻm xe hơi"
    if access_road_val is not None:
        if access_road_val >= 4.0:
            return "Hẻm xe hơi"
        if access_road_val > 0:
            return "Hẻm nhỏ"
    if re.search(r"\b(?:hẻm\s*ba\s*gác|hẻm\s*xe\s*máy|hẻm\s*nhỏ|hẻm\s*thông|hẻm\s*cụt)\b", lower):
        return "Hẻm nhỏ"
    if "mặt tiền" in lower and "mặt tiền hẻm" not in lower:
        return "Mặt tiền"
    if "hẻm" in lower:
        return "Hẻm nhỏ"
    return "Unknown"


def apply_description_fallback(record: dict[str, Any], full_text: str) -> None:
    """Dùng regex trên tiêu đề + mô tả để bù trường thiếu và sinh feature phụ."""
    if not full_text:
        return
    lower_text = full_text.lower()
    area_val = parse_first_float(record.get("Area"))

    if not record["Frontage"] or not record["Length"]:
        w, l = extract_dimensions(full_text, area_val)
        if not record["Frontage"] and w is not None:
            record["Frontage"] = f"{w:g} m"
        if not record["Length"] and l is not None:
            record["Length"] = f"{l:g} m"

    if not record["Access Road"]:
        m = re.search(
            r"(?:hẻm|đường\s*(?:trước nhà|vào|nhựa|bê tông)?|lộ giới)\s*"
            r"(?:xe hơi|xe tải|thông|rộng)?\s*(\d+(?:[.,]\d+)?)\s*m\b",
            lower_text,
        )
        if m:
            val = float(m.group(1).replace(",", "."))
            if 0.8 <= val <= 60.0:
                record["Access Road"] = f"{val:g} m"

    access_val = parse_first_float(record.get("Access Road"))
    record["Road_Type"] = classify_road_type(full_text, access_val)

    if not record["Floors"]:
        m_tret_lau = re.search(r"trệt\s*(?:và|\+)?\s*(\d+)\s*lầu\b", lower_text)
        m_tang = re.search(r"\b(\d+)\s*tầng\b", lower_text)
        m_tam = re.search(r"\b(\d+)\s*tấm\b", lower_text)
        if m_tret_lau:
            record["Floors"] = int(m_tret_lau.group(1)) + 1
        elif m_tang:
            val = int(m_tang.group(1))
            if 1 <= val <= 30:
                record["Floors"] = val
        elif m_tam:
            val = int(m_tam.group(1))
            if 1 <= val <= 20:
                record["Floors"] = val

    if not record["Bedrooms"]:
        m = re.search(r"\b(\d+)\s*(?:pn|phòng ngủ)\b", lower_text)
        if m:
            val = int(m.group(1))
            if 1 <= val <= 50:
                record["Bedrooms"] = val

    if not record["Bathrooms"]:
        m = re.search(r"\b(\d+)\s*(?:wc|toilet|nhà vệ sinh|vệ sinh|phòng tắm)\b", lower_text)
        if m:
            val = int(m.group(1))
            if 1 <= val <= 50:
                record["Bathrooms"] = val

    if not record["Legal Status"]:
        if "sổ hồng riêng" in lower_text or re.search(r"\bshr\b", lower_text):
            record["Legal Status"] = "Sổ hồng riêng"
        elif "sổ hồng" in lower_text:
            record["Legal Status"] = "Sổ hồng"
        elif "sổ đỏ" in lower_text:
            record["Legal Status"] = "Sổ đỏ"
        elif "hợp đồng mua bán" in lower_text or re.search(r"\bhđmb\b", lower_text):
            record["Legal Status"] = "Hợp đồng mua bán"
        elif "vi bằng" in lower_text:
            record["Legal Status"] = "Vi bằng"

    if not record["Furniture State"]:
        if "full nội thất" in lower_text or "đầy đủ nội thất" in lower_text:
            record["Furniture State"] = "Full nội thất"
        elif "nội thất cao cấp" in lower_text:
            record["Furniture State"] = "Nội thất cao cấp"
        elif "nội thất cơ bản" in lower_text:
            record["Furniture State"] = "Nội thất cơ bản"
        elif "nhà trống" in lower_text:
            record["Furniture State"] = "Nhà trống"

    record["Has_Elevator"] = 1 if "thang máy" in lower_text else 0
    record["Is_Boarding_House"] = 1 if BOARDING_HOUSE_RE.search(full_text) else 0


def parse_html_content(
    html: str,
    url: str,
    district: str,
    zone: str,
    include_description: bool,
    unknown_labels: set[str],
) -> dict[str, Any]:
    """Bóc tách 1 file HTML sang dict theo đúng schema."""
    soup = BeautifulSoup(html, "html.parser")
    record: dict[str, Any] = {col: None for col in RAW_COLUMNS}
    record["URL"] = url
    record["District"] = district
    record["Zone"] = zone
    record["Address"] = extract_address(soup, district)
    record["Post_Date"] = extract_post_date(soup)

    h1 = soup.find("h1")
    h1_text = clean_text(h1.get_text(" ", strip=True)) if h1 else ""
    record["Title"] = h1_text

    # 1. Bảng đặc điểm có cấu trúc
    for line in soup.select(".box-characteristics .line"):
        label_el = line.select_one(".line-label")
        text_el = line.select_one(".line-text")
        if not label_el or not text_el:
            continue
        label = clean_text(label_el.get_text(" ", strip=True))
        val = clean_text(text_el.get_text(" ", strip=True))
        if not val:
            continue
        col = map_label_to_column(label)
        if col:
            record[col] = val
        elif label:
            unknown_labels.add(label)

    # 2. Hộp tóm tắt đầu trang
    for item in soup.select(".box-text > div"):
        label_el = item.select_one(".label")
        value_el = item.select_one(".value")
        if not label_el or not value_el:
            continue
        col = map_label_to_column(label_el.get_text(" ", strip=True))
        val = clean_text(value_el.get_text(" ", strip=True))
        if col and val and not record[col]:
            record[col] = val

    # 3. Fallback regex + feature phụ
    desc_text = extract_description(soup)
    apply_description_fallback(record, f"{h1_text} . {desc_text}")
    if include_description:
        record["Description"] = desc_text
    return record


def resolve_html_path(raw_path: str) -> Path:
    """Chuyển đường dẫn tương đối trong manifest sang Path thực tế."""
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


def main() -> None:
    parser = argparse.ArgumentParser(
        description="[Silver] Parse offline HTML trong data/raw_html/ sang CSV"
    )
    parser.add_argument("--manifest", type=str, default=str(MANIFEST_PATH), help="Đường dẫn manifest.csv")
    parser.add_argument("--output", type=str, default=str(RAW_CSV_PATH), help="Đường dẫn file CSV đầu ra")
    parser.add_argument(
        "--include-description",
        action="store_true",
        help="Giữ thêm cột Description gốc để tự thử regex/NLP bằng pandas",
    )
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    output_path = Path(args.output)
    if not manifest_path.exists():
        print(f"[LỖI] Không tìm thấy manifest: {manifest_path}")
        print("Hãy chạy src/fetch_html.py trước.")
        sys.exit(1)

    manifest_df = pd.read_csv(manifest_path, encoding="utf-8-sig")
    manifest_df = manifest_df.drop_duplicates(subset=["listing_id"], keep="first")

    rows: list[dict[str, Any]] = []
    unknown_labels: set[str] = set()
    missing_files = 0

    for item in manifest_df.to_dict(orient="records"):
        html_path = resolve_html_path(str(item["html_path"]))
        if not html_path.exists():
            missing_files += 1
            continue
        html = html_path.read_text(encoding="utf-8", errors="replace")
        rec = parse_html_content(
            html=html,
            url=str(item["url"]),
            district=str(item["district"]),
            zone=str(item["zone"]),
            include_description=args.include_description,
            unknown_labels=unknown_labels,
        )
        rows.append(rec)

    columns = RAW_COLUMNS + (["Description"] if args.include_description else [])
    df = pd.DataFrame(rows, columns=columns)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("=" * 65)
    print(f"PARSE HOÀN TẤT: {len(df)} dòng -> {output_path}")
    if missing_files:
        print(f"  [CẢNH BÁO] Thiếu {missing_files} file HTML theo manifest.")
    if unknown_labels:
        print(f"  Nhãn đặc điểm chưa ánh xạ: {sorted(unknown_labels)}")

    if len(df) == 0:
        return

    print("\nPhân bố theo Zone:")
    for k, v in df["Zone"].value_counts(dropna=False).items():
        print(f"  - {k:<22}: {v:>4} dòng")

    print("\nTỷ lệ giá trị thiếu (Missing Values):")
    for col in RAW_COLUMNS:
        missing = int(df[col].isna().sum() + (df[col].astype(str).str.strip() == "").sum())
        pct = missing / len(df) * 100
        print(f"  - {col:<20}: thiếu {missing:>3}/{len(df)} ({pct:5.1f}%)")

    noise_cnt = int(df["Title"].fillna("").apply(lambda t: bool(NOISE_KEYWORDS_RE.search(str(t)))).sum())
    print(f"\nCó thang máy (Has_Elevator=1)     : {int((df['Has_Elevator'] == 1).sum())}")
    print(f"Nghi dãy trọ/CHDV (Boarding=1)    : {int((df['Is_Boarding_House'] == 1).sum())}")
    print(f"Tiêu đề nghi rác (thuê/ở ghép)    : {noise_cnt}")
    valid_dates = df["Post_Date"].dropna().astype(str)
    if len(valid_dates):
        print(f"Khoảng Post_Date                  : {valid_dates.min()} -> {valid_dates.max()}")


if __name__ == "__main__":
    main()
