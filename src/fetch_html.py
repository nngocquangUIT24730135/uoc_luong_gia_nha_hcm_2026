"""[BRONZE] Tải raw HTML từ batdongsan.vn về ổ đĩa kèm manifest.csv.

Ưu điểm:
- Chỉ tải mạng 1 lần duy nhất; mọi thử nghiệm regex/feature đều chạy offline bằng parse_html.py.
- Resume tự động dựa trên data/raw_html/manifest.csv và file r<id>.html đã tồn tại.
- Có retry + backoff nhẹ khi gặp lỗi mạng tạm thời.
- Hỗ trợ Ctrl+C dừng an toàn mà không mất tiến độ.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup

# Cho phép chạy trực tiếp: python src/fetch_html.py
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import (  # noqa: E402
    DEFAULT_HEADERS,
    DETAIL_URL_RE,
    DISTRICTS,
    MANIFEST_COLUMNS,
    MANIFEST_PATH,
    PROJECT_ROOT,
    RAW_HTML_DIR,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def extract_listing_id(url: str) -> str | None:
    """Tách mã tin dạng r225093 từ URL chi tiết."""
    m = DETAIL_URL_RE.match(url.strip())
    return m.group(1) if m else None


def fetch_with_retry(
    session: requests.Session,
    url: str,
    timeout: int = 15,
    max_retries: int = 3,
) -> requests.Response | None:
    """Tải URL với retry + exponential backoff cho lỗi tạm thời."""
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.get(url, timeout=timeout)
            if resp.status_code == 200:
                resp.encoding = resp.apparent_encoding or "utf-8"
                return resp
            if resp.status_code in (429, 500, 502, 503, 504):
                wait = 2.0 * attempt
                print(f"    [HTTP {resp.status_code}] Thử lại lần {attempt}/{max_retries} sau {wait:.0f}s...")
                time.sleep(wait)
                continue
            print(f"    [HTTP {resp.status_code}] Bỏ qua: {url}")
            return None
        except requests.RequestException as exc:
            if attempt < max_retries:
                wait = 2.0 * attempt
                print(f"    [LỖI MẠNG] {exc} — thử lại sau {wait:.0f}s...")
                time.sleep(wait)
            else:
                print(f"    [BỎ QUA] Lỗi sau {max_retries} lần thử: {url}")
                return None
    return None


def collect_district_urls(
    session: requests.Session,
    base_url: str,
    limit: int,
    max_pages: int,
    sleep_sec: float,
    seen_ids: set[str],
) -> list[tuple[str, str]]:
    """Quét danh sách trang của 1 quận, trả về list (listing_id, url) chưa từng tải."""
    found: list[tuple[str, str]] = []
    local_seen: set[str] = set()

    for page in range(1, max_pages + 1):
        if len(found) >= limit:
            break
        page_url = base_url if page == 1 else f"{base_url}/p{page}"
        resp = fetch_with_retry(session, page_url)
        if resp is None:
            break

        soup = BeautifulSoup(resp.text, "html.parser")
        new_on_page = 0
        for a_tag in soup.find_all("a", href=True):
            href = a_tag["href"].strip().rstrip("/")
            if href.startswith("/"):
                href = f"https://batdongsan.vn{href}"
            listing_id = extract_listing_id(href)
            if not listing_id or listing_id in seen_ids or listing_id in local_seen:
                continue
            local_seen.add(listing_id)
            found.append((listing_id, href))
            new_on_page += 1
            if len(found) >= limit:
                break

        time.sleep(sleep_sec)
        if new_on_page == 0:
            break

    return found


def load_manifest(manifest_path: Path) -> tuple[dict[str, int], set[str]]:
    """Đọc manifest hiện có để resume chính xác theo quận và listing_id."""
    counts_by_district: dict[str, int] = {}
    seen_ids: set[str] = set()
    if not manifest_path.exists():
        return counts_by_district, seen_ids

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lid = (row.get("listing_id") or "").strip()
            dist = (row.get("district") or "").strip()
            if lid:
                seen_ids.add(lid)
            if dist:
                counts_by_district[dist] = counts_by_district.get(dist, 0) + 1
    return counts_by_district, seen_ids


def append_manifest_row(manifest_path: Path, row: dict[str, str | int]) -> None:
    """Ghi nối 1 dòng vào manifest.csv (tạo header nếu file chưa tồn tại)."""
    file_exists = manifest_path.exists() and manifest_path.stat().st_size > 0
    with manifest_path.open("a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="[Bronze] Tải raw HTML từ batdongsan.vn về data/raw_html/"
    )
    parser.add_argument("--limit-per-district", type=int, default=30, help="Số tin mỗi quận (mặc định: 30)")
    parser.add_argument("--max-pages", type=int, default=4, help="Số trang tối đa quét mỗi quận")
    parser.add_argument("--sleep", type=float, default=1.5, help="Thời gian nghỉ giữa các request (giây)")
    parser.add_argument("--out-dir", type=str, default=str(RAW_HTML_DIR), help="Thư mục lưu file HTML")
    parser.add_argument("--manifest", type=str, default=str(MANIFEST_PATH), help="Đường dẫn file manifest.csv")
    parser.add_argument(
        "--only-districts",
        type=str,
        default="",
        help="Tùy chọn lọc quận (ngăn cách dấu phẩy), vd: \"Quận 1,Bình Thạnh\"",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    manifest_path = Path(args.manifest)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    selected = DISTRICTS
    if args.only_districts.strip():
        wanted = {x.strip().lower() for x in args.only_districts.split(",") if x.strip()}
        selected = [d for d in DISTRICTS if d[0].lower() in wanted]
        if not selected:
            print(f"[LỖI] Không khớp quận nào trong: {args.only_districts}")
            sys.exit(1)

    counts_by_district, seen_ids = load_manifest(manifest_path)
    if seen_ids:
        print(f"[RESUME] Manifest hiện có {len(seen_ids)} tin đã tải.")

    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)
    total_new = 0

    try:
        for d_idx, (district, zone, base_url) in enumerate(selected, start=1):
            have = counts_by_district.get(district, 0)
            need = args.limit_per_district - have
            if need <= 0:
                print(f"[{d_idx}/{len(selected)}] {district}: đã đủ {have} file HTML (bỏ qua).")
                continue

            print(f"\n[{d_idx}/{len(selected)}] {district} ({zone}) — cần tải thêm {need} tin...")
            targets = collect_district_urls(
                session=session,
                base_url=base_url,
                limit=need,
                max_pages=args.max_pages,
                sleep_sec=args.sleep,
                seen_ids=seen_ids,
            )
            print(f"  -> Tìm thấy {len(targets)} URL mới")

            for i, (listing_id, url) in enumerate(targets, start=1):
                html_file = out_dir / f"{listing_id}.html"
                if html_file.exists() and html_file.stat().st_size > 0:
                    print(f"    ({i}/{len(targets)}) Đã có sẵn {html_file.name}, bỏ qua request.")
                    status_code = 200
                else:
                    print(f"    ({i}/{len(targets)}) Tải {listing_id}: {url}")
                    resp = fetch_with_retry(session, url)
                    if resp is None:
                        continue
                    # Ghi file nguyên tử qua file tạm để tránh file hỏng khi Ctrl+C
                    tmp_file = html_file.with_suffix(".html.tmp")
                    tmp_file.write_text(resp.text, encoding="utf-8")
                    tmp_file.replace(html_file)
                    status_code = resp.status_code
                    time.sleep(args.sleep)

                try:
                    rel_path = html_file.resolve().relative_to(PROJECT_ROOT).as_posix()
                except ValueError:
                    rel_path = html_file.as_posix()

                append_manifest_row(
                    manifest_path,
                    {
                        "listing_id": listing_id,
                        "district": district,
                        "zone": zone,
                        "url": url,
                        "html_path": rel_path,
                        "fetched_at": datetime.now().isoformat(timespec="seconds"),
                        "status_code": status_code,
                    },
                )
                seen_ids.add(listing_id)
                counts_by_district[district] = counts_by_district.get(district, 0) + 1
                total_new += 1

    except KeyboardInterrupt:
        print("\n[DỪNG AN TOÀN] Đã nhận Ctrl+C. Toàn bộ tiến độ đã được lưu vào manifest.csv.")
        print("Chạy lại đúng câu lệnh cũ để tiếp tục tải các tin còn thiếu.")

    print("\n" + "=" * 60)
    print(f"TỔNG KẾT FETCH: +{total_new} file mới | Tổng trong manifest: {len(seen_ids)} file")
    print(f"Thư mục HTML : {out_dir}")
    print(f"File manifest: {manifest_path}")


if __name__ == "__main__":
    main()
