# Project Brief: Thu thập Dữ liệu BĐS TP. HCM 2026 & Phân tích Hồi quy

> **Trạng thái:** Đã hoàn tất pipeline, làm sạch dữ liệu, EDA/trực quan hóa và chạy mô hình `LinearRegression` (xem commit `304315c`).

## 1. Mục tiêu & Phạm vi thực tế
Tự xây dựng bộ dữ liệu bất động sản (BĐS) cho **khu vực TP. HCM (cũ) năm 2026** dựa trên cấu trúc của bộ dữ liệu Kaggle `vietnam-housing-dataset-2024`, phục vụ môn học **Phân tích và Trực quan hóa dữ liệu**.

* **Nguồn dữ liệu:** `batdongsan.vn` (HTML tĩnh, không CAPTCHA). Toàn bộ dữ liệu sạch đều có `Post_Date` thuộc năm **2026**.
* **Phạm vi khu vực:** Đủ **22/22 quận, huyện và TP. Thủ Đức** thuộc TP. HCM (cũ), chia thành 4 `Zone`:
  * **`Trung tâm` (7):** Quận 1, Quận 3, Quận 4, Quận 5, Quận 10, Phú Nhuận, Bình Thạnh.
  * **`Cận trung tâm` (7):** Quận 6, Quận 7, Quận 8, Quận 11, Tân Bình, Tân Phú, Gò Vấp.
  * **`Vùng ven nội thành` (3):** Quận 12, Bình Tân, TP. Thủ Đức.
  * **`Ngoại thành` (5):** Bình Chánh, Nhà Bè, Hóc Môn, Củ Chi, Cần Giờ *(nguồn ít tin)*.
* **Quy mô dữ liệu:** **642 dòng thô** → lọc sạch còn **424 dòng** nhà ở phổ thông.
* **Đầu ra chính của đồ án:**
  1. Pipeline 3 lớp: `src/config.py`, `src/fetch_html.py`, `src/parse_html.py`, `src/clean_data.py`.
  2. Dữ liệu: `data/hcm_housing_2026_raw.csv`, `data/hcm_housing_2026_clean.csv`, `data/outliers_review.csv`, `data/data_funnel.json` *(cache HTML gốc nằm tại `data/raw_html/`, được `.gitignore`)*.
  3. Notebook phân tích & hồi quy: `notebooks/analysis_and_regression.ipynb` *(đã chạy sẵn output)*.
  4. Bộ 8 biểu đồ 300 DPI: `reports/figures/01_data_funnel.png` → `08_residuals_and_coefficients.png`.

---

## 2. Cấu trúc dữ liệu (Schema)

### A. 12 cột gốc (mô phỏng `vietnam-housing-dataset-2024`)
| Tên cột | Kiểu dữ liệu | Mô tả / Đơn vị |
| :--- | :--- | :--- |
| `Address` | String | Địa chỉ đầy đủ (Phường/Xã, Quận/Huyện/TP. Thủ Đức, TP. HCM) |
| `Area` | Float | Diện tích ($m^2$) |
| `Frontage` | Float | Chiều ngang mặt tiền ($m$) — bổ sung regex `WxL` & `ngang X dài Y` |
| `Access Road` | Float | Độ rộng đường/hẻm vào ($m$) |
| `House Direction` | Categorical | Hướng nhà (thiếu nhiều → điền `"Unknown"`) |
| `Balcony Direction` | Categorical | Hướng ban công (**97.9% `"Unknown"`**, loại khi train) |
| `Floors` | Float/Int | Số tầng |
| `Bedrooms` | Float/Int | Số phòng ngủ |
| `Bathrooms` | Float/Int | Số phòng vệ sinh (WC) |
| `Legal Status` | Categorical | Tình trạng pháp lý (**97.4% `"Sổ đỏ/ Sổ hồng"`**, loại khi train) |
| `Furniture State` | Categorical | Tình trạng nội thất (đã chuẩn hóa gộp nhãn đồng nghĩa) |
| **`Price`** | **Float** | **Giá bán (Tỷ VNĐ) — Biến mục tiêu ($y$)** |

### B. Các cột bổ sung phục vụ Data Cleaning, EDA & Regression
| Tên cột | Nơi lưu | Mô tả |
| :--- | :--- | :--- |
| `District` | Raw + Clean | Quận/Huyện/TP. Thủ Đức (lấy trực tiếp từ URL danh mục, chính xác 100%) |
| `Zone` | Raw + Clean | Nhóm 4 vùng (`Trung tâm`, `Cận trung tâm`, `Vùng ven nội thành`, `Ngoại thành`) |
| `Length` | Raw + Clean | Chiều dài ($m$) trích kèm từ `WxL` để kiểm chứng `Frontage × Length ≈ Area` |
| `Area_Mismatch` | Clean | Cờ `0/1` đánh dấu dòng lệch `(Frontage × Length) / Area` ngoài `[0.5, 2.0]` |
| `Road_Type` | Raw + Clean | `Mặt tiền` / `Hẻm xe hơi` / `Hẻm nhỏ` / `Unknown` (bù đắp cho `Access Road` thiếu nhiều) |
| `Has_Elevator` | Raw + Clean | Cờ `0/1` có thang máy |
| `Price_per_m2` | Clean *(EDA)* | `Price * 1000 / Area` (triệu VNĐ/$m^2$) — **bỏ khi train để tránh data leakage** |
| `Post_Date` | Raw + Clean | Ngày đăng từ JSON-LD (xác thực dữ liệu năm 2026) |
| `Is_Boarding_House`, `Title`, `URL`, `Description` | Raw | Phục vụ lọc dãy trọ/CHDV, lọc tin rác và đối chiếu nguồn gốc |

---

## 3. Quy trình kỹ thuật (Bronze → Silver → Gold → Analysis)

### Bước 1: `[Bronze]` Tải Raw HTML (`src/fetch_html.py`)
* Tải trang chi tiết từ 22 quận/huyện trên `batdongsan.vn` (`--limit-per-district 30 --max-pages 4`, `sleep=1.5s`, retry/backoff).
* Ghi nguyên tử từng file vào `data/raw_html/r<id>.html` kèm mục lục `data/raw_html/manifest.csv`, hỗ trợ `Ctrl+C` và resume tự động.

### Bước 2: `[Silver]` Parse Offline (`src/parse_html.py`)
* Đọc offline HTML bằng `BeautifulSoup` → xuất `data/hcm_housing_2026_raw.csv` (**642 dòng**, `utf-8-sig`).
* Ưu tiên bảng `.box-characteristics` và `.box-text`, fallback regex nhẹ trên tiêu đề + mô tả `#more1`.

### Bước 3: `[Gold]` Làm sạch & Kiểm toán phễu (`src/clean_data.py`)
Phễu lọc thực tế (lưu tại `data/data_funnel.json`):
1. Dữ liệu thô (Silver): **642**
2. Sau lọc trùng URL & kiểm tra `Price`/`Area` hợp lệ: **642**
3. Sau lọc tin rác theo `Title` (`ở ghép`, `pass phòng`, `cho thuê`...): **640**
4. Sau lọc `dãy trọ/CHDV` (`--drop-boarding-house`): **583**
5. Sau lọc `--strict-residential` (bỏ kho xưởng, đất nền, tòa nhà, khách sạn, `Price > 60`, `PN/WC > 15`): **548**
6. Sau dedup chặt `(Address, Area, Price)`: **478**
7. Sau dedup mềm `(District, Price ±0.1 tỷ, Area ±5%)` (giữ dòng ít missing nhất): **457**
8. Sau lọc lỗi cực đoan (`Price < 0.1` hoặc `Area` ngoài `[10, 1500]`): **445**
9. Sau lọc ngoại lai Tukey IQR (`k=1.5`) trên `Price_per_m2` theo từng `Zone`: **424** *(lưu ngoại lai tại `data/outliers_review.csv`)*

* Chuẩn hóa biến phân loại (`"Unknown"` + gộp nhãn `Furniture State`).
* **Chống Data Leakage:** Biến số **giữ nguyên `NaN`** trong `hcm_housing_2026_clean.csv`; việc điền `median` được thực hiện bên trong `sklearn.Pipeline` sau khi chia train/test.

### Bước 4: EDA & Trực quan hóa (`notebooks/analysis_and_regression.ipynb`)
Xuất 8 biểu đồ PNG 300 DPI vào `reports/figures/`:
1. `01_data_funnel.png` — Phễu lọc dữ liệu & tỷ lệ missing biến số.
2. `02_price_distribution.png` — Histogram/KDE & Boxplot của `Price` và `log(1 + Price)`.
3. `03_zone_district_comparison.png` — Boxplot `Price_per_m2` theo `Zone` và `District` (kèm `n`).
4. `04_road_type_elevator.png` — So sánh đơn giá/giá theo `Road_Type` và `Has_Elevator`.
5. `05_correlation_heatmap.png` — Ma trận tương quan Pearson trên dữ liệu thật (không impute).
6. `06_area_vs_price_regplot.png` — Scatter + đường hồi quy `Area` vs `Price` theo `Zone`.
7. `07_actual_vs_predicted.png` — Giá thực tế vs Giá dự đoán (`LinearRegression`).
8. `08_residuals_and_coefficients.png` — Phân phối phần dư & Top 15 hệ số $\beta$ chuẩn hóa.

### Bước 5: Mô hình Hồi quy (`LinearRegression`)
* Do trọng tâm môn học là **Phân tích và Trực quan hóa dữ liệu**, notebook giữ gọn **1 mô hình duy nhất là `LinearRegression`** (bên trong `sklearn.Pipeline`: `SimpleImputer(median)` + `StandardScaler` + `OneHotEncoder(drop="first")`).
* **Bộ feature sạch:**
  * Biến số: `Area`, `Frontage`, `Floors`, `Bedrooms`, `Bathrooms`, `Has_Elevator` *(bỏ `Access Road` thiếu >80% và `Length` để giảm đa cộng tuyến với `Area`)*.
  * Biến phân loại: `Road_Type` + biến vị trí *(bỏ `Balcony Direction` 97.9% `Unknown`, `Legal Status` 97.4% `Sổ đỏ/ Sổ hồng`, `House Direction` và `Furniture State` thiếu >80%)*.
* **So sánh 2 cấp độ mịn vị trí (`80/20` stratified theo `Zone` + `5-Fold CV`):**
  * **`District` (22 quận/huyện, 30 đặc trưng sau OHE):** `CV RMSE = 5.439 tỷ`, `CV R² = 0.368` *(tốt hơn!)*
  * **`Zone` (4 vùng, 12 đặc trưng sau OHE):** `CV RMSE = 5.662 tỷ`, `CV R² = 0.313`
  * *(Lưu ý: `Test_R2` trên 1 lần chia 80/20 đơn lẻ là âm do mẫu nhỏ dễ dính nhà giá cao ở tập test — vì vậy dùng `5-Fold CV` phản ánh năng lực mô hình khách quan hơn.)*

---

## 4. Lưu ý & Hạn chế dữ liệu cần nêu trong báo cáo
* Giá trên web là **giá rao bán** (thường cao hơn giá giao dịch thực tế để thương lượng).
* Một số tin nội thành nhập **diện tích sàn sử dụng** thay vì diện tích đất (`Area_Mismatch=1`) làm giảm ảo `Price_per_m2`.
* `Cần Giờ` có mẫu nhỏ (`n=7`, trung vị `116.7 triệu/m²`) và lẫn các tin nhà phố dự án Vinhomes đẩy trung vị đơn giá lên cao.
* `Legal Status` mặc định `"Sổ đỏ/ Sổ hồng"` trên form đăng tin `batdongsan.vn` nên ít phương sai thực tế.
