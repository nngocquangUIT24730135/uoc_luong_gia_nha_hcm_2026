# Đồ án: Phân tích & Mô hình Hồi quy Giá nhà TP. HCM 2026

Dự án tự thu thập và xây dựng bộ dữ liệu BĐS **TP. HCM (cũ) — 22 quận/huyện/TP** từ `batdongsan.vn` theo kiến trúc **Bronze → Silver → Gold**, đảm bảo tái lập 100% và chống rò rỉ dữ liệu (*Data Leakage*).

## Cấu trúc thư mục
```text
├── src/
│   ├── config.py                # Cấu hình 22 quận/huyện, Zone, schema, regex
│   ├── fetch_html.py            # [Bronze] Tải raw HTML về data/raw_html/ + manifest.csv
│   ├── parse_html.py            # [Silver] Parse HTML offline -> data/hcm_housing_2026_raw.csv
│   └── clean_data.py            # [Gold]   Làm sạch, dedup, IQR -> data/hcm_housing_2026_clean.csv
├── data/
│   ├── raw_html/                # HTML gốc (gitignore)
│   ├── hcm_housing_2026_raw.csv
│   ├── hcm_housing_2026_clean.csv
│   ├── outliers_review.csv      # Danh sách ngoại lai để tự kiểm tra
│   └── data_funnel.json         # Số liệu phễu dữ liệu cho biểu đồ báo cáo
├── notebooks/
│   └── analysis_and_regression.ipynb
├── reports/figures/             # Biểu đồ xuất PNG 300 DPI
├── requirements.txt
└── .gitignore
```

## Cách tự chạy pipeline (PowerShell)

### 1. Cài đặt thư viện bằng `uv`
```powershell
uv pip install -r requirements.txt
```

### 2. [Bronze] Tải Raw HTML offline (~640 tin, dừng `Ctrl+C` và chạy lại để resume)
```powershell
# (Tùy chọn) Chạy thử nhanh 2 quận:
.\.venv\Scripts\python.exe src/fetch_html.py --only-districts "Quận 1,Bình Thạnh" --limit-per-district 5 --max-pages 1

# Chạy đầy đủ 22 quận/huyện:
.\.venv\Scripts\python.exe src/fetch_html.py --limit-per-district 30 --max-pages 4
```

### 3. [Silver] Parse HTML offline sang CSV (~2–4 giây)
```powershell
.\.venv\Scripts\python.exe src/parse_html.py --include-description
```

### 4. [Gold] Làm sạch dữ liệu & xuất Data Quality Report (~1 giây)
```powershell
.\.venv\Scripts\python.exe src/clean_data.py --drop-boarding-house
```

### 5. Mở Notebook EDA, VIF & Hồi quy
```powershell
.\.venv\Scripts\jupyter.exe notebook notebooks/analysis_and_regression.ipynb
```

## Lưu ý chống Data Leakage
* `Price_per_m2` chỉ dùng cho EDA và lọc ngoại lai IQR — **bị loại khỏi tập đặc trưng `X`**.
* `data/hcm_housing_2026_clean.csv` **giữ nguyên `NaN` ở biến số**; `SimpleImputer(strategy="median")` được đặt **bên trong `sklearn.Pipeline`** và chỉ `.fit()` trên tập `train`.
