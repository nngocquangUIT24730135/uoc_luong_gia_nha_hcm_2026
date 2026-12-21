"""[GOLD] Làm sạch dữ liệu từ Silver (raw.csv) -> Gold (clean.csv).

Nguyên tắc chuẩn Data Science:
1. Ghi lại đầy đủ phễu kiểm toán dữ liệu (data_funnel.json) để đưa vào báo cáo.
2. Dedup thông minh theo (Address chuẩn hóa, Area, Price) — giữ dòng ít missing nhất.
3. Lọc ngoại lai 2 lớp: ngưỡng lỗi nhập liệu cực đoan + IQR Price_per_m2 theo từng Zone.
   Xuất danh sách ngoại lai ra data/outliers_review.csv để tự kiểm tra trước khi kết luận.
4. CHỐNG DATA LEAKAGE:
   - Biến phân loại điền "Unknown".
   - Biến số GIỮ NGUYÊN NaN trong clean.csv để không bóp méo biểu đồ EDA;
     việc điền median sẽ nằm bên trong sklearn.Pipeline (chỉ fit trên tập train).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import (  # noqa: E402
    CLEAN_CSV_PATH,
    FUNNEL_JSON_PATH,
    NOISE_KEYWORDS_RE,
    OUTLIERS_CSV_PATH,
    RAW_CSV_PATH,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Từ khóa thương mại/đất/xưởng cần lọc khi bật --strict-residential
NON_RESIDENTIAL_RE = re.compile(
    r"(?:tòa\s*nhà|building|kho\s*xưởng|nhà\s*xưởng|xưởng\s*sản\s*xuất|"
    r"khách\s*sạn|đất\s*phân\s*lô|đất\s*khu\s*phân\s*lô|bán\s*đất|đất\s*nhà\s*vip)",
    re.IGNORECASE,
)


def normalize_furniture(value: Any) -> str:
    """Chuẩn hóa & gộp nhãn đồng nghĩa/chữ hoa-thường của Furniture State."""
    if pd.isna(value):
        return "Unknown"
    s = re.sub(r"\s+", " ", str(value).lower()).strip()
    if not s or s == "unknown":
        return "Unknown"
    if "cao cấp" in s:
        return "Nội thất cao cấp"
    if "full" in s or "đầy đủ" in s:
        return "Full nội thất"
    if "cơ bản" in s:
        return "Nội thất cơ bản"
    if "trống" in s:
        return "Nhà trống"
    return str(value).strip()


def soft_dedup_by_district_price_area(df: pd.DataFrame, area_tol: float = 0.05) -> pd.DataFrame:
    """Dedup mềm theo (District, Price làm tròn 0.1 tỷ) nếu chênh lệch Area <= area_tol.

    Giữ lại dòng có ít giá trị khuyết (missing) nhất trong mỗi cụm trùng.
    """
    work = df.copy()
    work["_missing_cnt"] = work.isna().sum(axis=1)
    work["_price_bin"] = work["Price"].round(1)
    work = work.sort_values(by=["_missing_cnt"], ascending=True)

    keep_indices: list[Any] = []
    kept_areas_by_key: dict[tuple[str, float], list[float]] = {}

    for idx, row in work.iterrows():
        key = (str(row.get("District", "")), float(row["_price_bin"]))
        area = float(row["Area"])
        seen_areas = kept_areas_by_key.get(key, [])
        is_dup = any(abs(area - a) / max(area, a) <= area_tol for a in seen_areas)
        if not is_dup:
            keep_indices.append(idx)
            kept_areas_by_key.setdefault(key, []).append(area)

    return df.loc[keep_indices].copy()


def parse_number(value: Any) -> float:
    """Tách số thực đầu tiên từ chuỗi (vd: '208 m²' -> 208.0, '6 phòng' -> 6.0)."""
    if pd.isna(value):
        return np.nan
    s = str(value).strip()
    if not s:
        return np.nan
    m = re.search(r"(\d+(?:[.,]\d+)?)", s)
    if not m:
        return np.nan
    try:
        return float(m.group(1).replace(",", "."))
    except ValueError:
        return np.nan


def parse_price_to_billion(value: Any, area: float) -> float:
    """Quy đổi chuỗi giá VNĐ về đơn vị Tỷ VNĐ.

    Ví dụ:
    - '6 tỷ 690 triệu' -> 6.69
    - '14 tỷ'          -> 14.0
    - '850 triệu'      -> 0.85
    - '120 triệu/m²'   -> 120 * area / 1000
    - 'Thỏa thuận'     -> NaN
    """
    if pd.isna(value):
        return np.nan
    s = re.sub(r"\s+", " ", str(value).lower()).strip()
    if not s or any(k in s for k in ("thỏa thuận", "thoa thuan", "liên hệ", "lien he")):
        return np.nan

    # Giá theo m²
    if "/m" in s:
        num = parse_number(s)
        if pd.isna(num) or pd.isna(area) or area <= 0:
            return np.nan
        if "tỷ" in s:
            return num * area
        if "triệu" in s:
            return (num * area) / 1000.0
        return np.nan

    total = 0.0
    matched = False
    m_ty = re.search(r"(\d+(?:[.,]\d+)?)\s*tỷ", s)
    m_trieu = re.search(r"(\d+(?:[.,]\d+)?)\s*triệu", s)
    m_nghin = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:nghìn|ngàn)", s)

    if m_ty:
        total += float(m_ty.group(1).replace(",", "."))
        matched = True
    if m_trieu:
        total += float(m_trieu.group(1).replace(",", ".")) / 1000.0
        matched = True
    if m_nghin:
        total += float(m_nghin.group(1).replace(",", ".")) / 1_000_000.0
        matched = True

    if matched and total > 0:
        return round(total, 4)
    return np.nan


def normalize_address(addr: Any) -> str:
    """Chuẩn hóa nhẹ địa chỉ để phát hiện trùng lặp khác URL."""
    if pd.isna(addr):
        return ""
    s = str(addr).lower()
    s = re.sub(r"[^a-z0-9à-ỹ\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def flag_iqr_outliers(df: pd.DataFrame, group_col: str, target_col: str, k: float = 1.5) -> pd.Series:
    """Gắn cờ ngoại lai theo phương pháp Tukey IQR trong từng nhóm (Zone)."""
    is_outlier = pd.Series(False, index=df.index)
    for _, grp in df.groupby(group_col, dropna=False):
        vals = grp[target_col].dropna()
        if len(vals) < 10:
            continue
        q1 = vals.quantile(0.25)
        q3 = vals.quantile(0.75)
        iqr = q3 - q1
        if iqr <= 0:
            continue
        lower = q1 - k * iqr
        upper = q3 + k * iqr
        mask = (grp[target_col] < lower) | (grp[target_col] > upper)
        is_outlier.loc[grp.index[mask]] = True
    return is_outlier


def main() -> None:
    parser = argparse.ArgumentParser(description="[Gold] Làm sạch raw CSV -> clean CSV")
    parser.add_argument("--input", type=str, default=str(RAW_CSV_PATH), help="File CSV thô đầu vào")
    parser.add_argument("--output", type=str, default=str(CLEAN_CSV_PATH), help="File CSV sạch đầu ra")
    parser.add_argument("--outliers-out", type=str, default=str(OUTLIERS_CSV_PATH), help="File lưu ngoại lai để rà soát")
    parser.add_argument("--funnel-out", type=str, default=str(FUNNEL_JSON_PATH), help="File JSON lưu phễu dữ liệu")
    parser.add_argument(
        "--drop-boarding-house",
        action="store_true",
        help="Loại bỏ tin dãy trọ / CHDV (Is_Boarding_House == 1) khỏi tập nhà ở",
    )
    parser.add_argument(
        "--strict-residential",
        action="store_true",
        help="Lọc thêm kho xưởng, đất nền, tòa nhà, khách sạn & giới hạn Price<=60, PN/WC<=15",
    )
    parser.add_argument("--iqr-k", type=float, default=1.5, help="Hệ số Tukey IQR (mặc định: 1.5)")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[LỖI] Không tìm thấy file đầu vào: {input_path}")
        sys.exit(1)

    df = pd.read_csv(input_path, encoding="utf-8-sig")
    funnel: list[dict[str, Any]] = [{"step": "Dữ liệu thô (Silver)", "rows": int(len(df))}]

    # 1. Loại trùng URL
    if "URL" in df.columns:
        df = df.drop_duplicates(subset=["URL"], keep="first").copy()
        funnel.append({"step": "Sau lọc trùng URL", "rows": int(len(df))})

    # 2. Chuẩn hóa số thực & đơn vị Price (Tỷ VNĐ)
    df["Area"] = df["Area"].apply(parse_number)
    for col in ("Frontage", "Length", "Access Road", "Floors", "Bedrooms", "Bathrooms"):
        if col in df.columns:
            df[col] = df[col].apply(parse_number)
    df["Price"] = [parse_price_to_billion(p, a) for p, a in zip(df["Price"], df["Area"])]

    # 3. Loại dòng thiếu Price / Area hoặc <= 0
    df = df.dropna(subset=["Price", "Area"]).copy()
    df = df[(df["Price"] > 0) & (df["Area"] > 0)].copy()
    funnel.append({"step": "Có Price & Area hợp lệ", "rows": int(len(df))})

    # 4. Lọc từ khóa rác (ở ghép, pass phòng, cho thuê...)
    if "Title" in df.columns:
        is_noise = df["Title"].fillna("").apply(lambda t: bool(NOISE_KEYWORDS_RE.search(str(t))))
        df = df[~is_noise].copy()
        funnel.append({"step": "Sau lọc tin rác (Title)", "rows": int(len(df))})

    # 5. (Tùy chọn) Loại dãy trọ / CHDV
    if args.drop_boarding_house and "Is_Boarding_House" in df.columns:
        df = df[df["Is_Boarding_House"].fillna(0).astype(int) == 0].copy()
        funnel.append({"step": "Sau lọc dãy trọ/CHDV", "rows": int(len(df))})

    # 5b. (Tùy chọn) Lọc chặt nhà ở phổ thông (bỏ kho xưởng, đất, tòa nhà, nhà siêu lớn)
    if args.strict_residential:
        non_res_mask = pd.Series(False, index=df.index)
        if "Title" in df.columns:
            non_res_mask = df["Title"].fillna("").apply(lambda t: bool(NON_RESIDENTIAL_RE.search(str(t))))
        too_big = (
            (df["Price"] > 60.0)
            | (df["Bedrooms"].notna() & (df["Bedrooms"] > 15))
            | (df["Bathrooms"].notna() & (df["Bathrooms"] > 15))
        )
        df = df[~(non_res_mask | too_big)].copy()
        funnel.append({"step": "Sau lọc strict-residential", "rows": int(len(df))})

    # 6. Dedup thông minh theo (Address chuẩn hóa, Area, Price) -> giữ dòng ít missing nhất
    df["_addr_norm"] = df["Address"].apply(normalize_address)
    df["_area_r"] = df["Area"].round(1)
    df["_price_r"] = df["Price"].round(2)
    df["_missing_cnt"] = df.isna().sum(axis=1)
    df = (
        df.sort_values(by=["_missing_cnt"], ascending=True)
        .drop_duplicates(subset=["_addr_norm", "_area_r", "_price_r"], keep="first")
        .drop(columns=["_addr_norm", "_area_r", "_price_r", "_missing_cnt"])
        .copy()
    )
    funnel.append({"step": "Sau lọc trùng nội dung (chặt)", "rows": int(len(df))})

    # 6b. Dedup mềm theo (District, Price≈0.1 tỷ, Area lệch <= 5%)
    before_soft = len(df)
    df = soft_dedup_by_district_price_area(df, area_tol=0.05)
    soft_removed = before_soft - len(df)
    funnel.append({"step": "Sau lọc trùng mềm (District/Price/Area)", "rows": int(len(df))})

    # 7. Ngưỡng lỗi nhập liệu cực đoan (domain sanity)
    sanity_mask = (df["Price"] >= 0.1) & (df["Area"] >= 10.0) & (df["Area"] <= 1500.0)
    extreme_df = df[~sanity_mask].copy()
    extreme_df["Outlier_Reason"] = "Extreme_Sanity (Price<0.1 hoặc Area ngoài [10,1500])"
    df = df[sanity_mask].copy()
    funnel.append({"step": "Sau lọc lỗi cực đoan", "rows": int(len(df))})

    # 8. Tính Price_per_m2 (CHỈ DÙNG CHO EDA & LỌC OUTLIER — KHÔNG DÙNG TRAIN!)
    df["Price_per_m2"] = (df["Price"] * 1000.0) / df["Area"]

    # 9. Lọc ngoại lai Tukey IQR theo từng Zone
    iqr_flag = flag_iqr_outliers(df, group_col="Zone", target_col="Price_per_m2", k=args.iqr_k)
    iqr_df = df[iqr_flag].copy()
    iqr_df["Outlier_Reason"] = f"IQR_{args.iqr_k}_Price_per_m2_by_Zone"
    df = df[~iqr_flag].copy()
    funnel.append({"step": f"Sau lọc IQR (k={args.iqr_k}) theo Zone", "rows": int(len(df))})

    # Lưu danh sách ngoại lai để tự kiểm tra
    outliers_all = pd.concat([extreme_df, iqr_df], ignore_index=True)
    outliers_path = Path(args.outliers_out)
    outliers_path.parent.mkdir(parents=True, exist_ok=True)
    outliers_all.to_csv(outliers_path, index=False, encoding="utf-8-sig")

    # 10. Chuẩn hóa biến phân loại (biến số giữ NaN để Pipeline impute chống leakage!)
    cat_cols = ["Road_Type", "House Direction", "Balcony Direction", "Legal Status", "Furniture State"]
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
    if "Furniture State" in df.columns:
        df["Furniture State"] = df["Furniture State"].apply(normalize_furniture)

    # 10b. Cờ Area_Mismatch kiểm chứng chéo Frontage x Length vs Area
    df["Area_Mismatch"] = 0
    if "Frontage" in df.columns and "Length" in df.columns:
        has_both = df["Frontage"].notna() & df["Length"].notna() & (df["Area"] > 0)
        ratio = (df.loc[has_both, "Frontage"] * df.loc[has_both, "Length"]) / df.loc[has_both, "Area"]
        mismatch_idx = ratio[(ratio < 0.5) | (ratio > 2.0)].index
        df.loc[mismatch_idx, "Area_Mismatch"] = 1

    # Đảm bảo cột nhị phân là int
    for col in ("Has_Elevator", "Is_Boarding_House", "Area_Mismatch"):
        if col in df.columns:
            df[col] = df[col].fillna(0).astype(int)

    # Bỏ Description & các cột text dài nếu không cần ở clean CSV (giữ Address, Title gọn hoặc URL để audit? Giữ gọn sạch)
    keep_order = [
        c for c in [
            "Address",
            "District",
            "Zone",
            "Area",
            "Frontage",
            "Length",
            "Area_Mismatch",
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
            "Price_per_m2",
            "Post_Date",
        ]
        if c in df.columns
    ]
    df_clean = df[keep_order].reset_index(drop=True)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(output_path, index=False, encoding="utf-8-sig")

    funnel_path = Path(args.funnel_out)
    funnel_path.write_text(json.dumps(funnel, ensure_ascii=False, indent=2), encoding="utf-8")

    # In báo cáo kiểm toán phễu dữ liệu
    print("=" * 65)
    print("PHỄU KIỂM TOÁN DỮ LIỆU (DATA FUNNEL):")
    for stage in funnel:
        print(f"  - {stage['step']:<40}: {stage['rows']:>4} dòng")
    print("=" * 65)
    print(f"Dữ liệu sạch     : {output_path} ({len(df_clean)} dòng, {len(df_clean.columns)} cột)")
    print(f"Ngoại lai review : {outliers_path} ({len(outliers_all)} dòng)")
    print(f"Phễu JSON        : {funnel_path}")

    if len(df_clean):
        print("\nPhân bố sạch theo Zone:")
        for k, v in df_clean["Zone"].value_counts().items():
            med_ppm = df_clean.loc[df_clean["Zone"] == k, "Price_per_m2"].median()
            print(f"  - {k:<22}: {v:>4} dòng | Trung vị: {med_ppm:6.1f} triệu/m²")

        # Kiểm chứng chéo Frontage x Length vs Area
        if "Area_Mismatch" in df_clean.columns:
            bad = int((df_clean["Area_Mismatch"] == 1).sum())
            both_n = int((df_clean["Frontage"].notna() & df_clean["Length"].notna()).sum())
            print(f"\nDedup mềm đã loại     : {soft_removed} dòng")
            print(f"Kiểm chứng W×L vs Area: {both_n - bad}/{both_n} dòng hợp lý ({bad} dòng gắn cờ Area_Mismatch=1)")

        if "Furniture State" in df_clean.columns:
            print("\nFurniture State sau chuẩn hóa:")
            for k, v in df_clean["Furniture State"].value_counts().items():
                print(f"  - {k:<20}: {v:>4} dòng")

        # Cảnh báo cột có phương sai gần 0
        print("\nKiểm tra phương sai thấp (nên loại khỏi Regression):")
        for col in ("Balcony Direction", "Legal Status", "House Direction"):
            if col in df_clean.columns:
                top_pct = df_clean[col].value_counts(normalize=True).iloc[0] * 100
                top_val = df_clean[col].value_counts().index[0]
                if top_pct >= 90:
                    print(f"  [!] {col}: {top_pct:.1f}% là '{top_val}'")


if __name__ == "__main__":
    main()
