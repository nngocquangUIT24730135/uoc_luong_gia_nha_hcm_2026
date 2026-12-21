# Project Brief: Thu thập Dữ liệu BĐS TP. HCM 2026 & Xây dựng Mô hình Hồi quy

## 1. Mục tiêu dự án
Tự dựng lại một bộ dữ liệu bất động sản (BĐS) cho **khu vực TP. Hồ Chí Minh (năm 2026)** dựa trên cấu trúc (schema) của bộ dữ liệu Kaggle `vietnam-housing-dataset-2024`, phục vụ cho môn học **Phân tích và Trực quan hóa dữ liệu**.

* **Quy mô dữ liệu:** 200 – 300 dòng dữ liệu sạch (sau khi lọc trùng lặp và loại bỏ ngoại lai vô lý).
* **Phạm vi khoanh vùng:** Chỉ lấy **1 loại hình duy nhất** (ví dụ: *Nhà riêng* hoặc *Căn hộ chung cư*) tại **3–5 quận/khu vực** thuộc TP. HCM (ví dụ: TP. Thủ Đức, Bình Thạnh, Gò Vấp, Quận 7) để giảm nhiễu cho mô hình hồi quy.
* **Đầu ra mong muốn:**
  1. Script thu thập dữ liệu (`scraper.py`) và file dữ liệu thô (`hcm_housing_2026_raw.csv`).
  2. Notebook/Script làm sạch, trực quan hóa và huấn luyện mô hình hồi quy (`analysis_and_regression.ipynb` hoặc `.py`).
  3. File dữ liệu đã làm sạch (`hcm_housing_2026_clean.csv`).

---

## 2. Cấu trúc dữ liệu (Schema)
Dữ liệu cần thu thập và chuẩn hóa theo 12 cột sau (mô phỏng bộ gốc `vietnam-housing-dataset-2024`):

| Tên cột | Kiểu dữ liệu | Mô tả / Đơn vị |
| :--- | :--- | :--- |
| `Address` | String | Địa chỉ đầy đủ (Phường/Xã, Quận/Huyện/TP. Thủ Đức, TP. HCM) |
| `Area` | Float | Diện tích ($m^2$) |
| `Frontage` | Float | Chiều ngang mặt tiền ($m$) |
| `Access Road` | Float | Độ rộng đường/hẻm vào ($m$) |
| `House Direction` | Categorical | Hướng nhà (Đông, Tây, Nam, Bắc, Đông Nam...) |
| `Balcony Direction` | Categorical | Hướng ban công |
| `Floors` | Int | Số tầng |
| `Bedrooms` | Int | Số phòng ngủ |
| `Bathrooms` | Int | Số phòng vệ sinh (WC) |
| `Legal Status` | Categorical | Tình trạng pháp lý (Sổ hồng/Sổ đỏ, Hợp đồng mua bán...) |
| `Furniture State` | Categorical | Tình trạng nội thất (Full nội thất, Cơ bản, Nhà trống...) |
| **`Price`** | **Float** | **Giá bán (Tỷ VNĐ) — Biến mục tiêu ($y$)** |

---

## 3. Yêu cầu kỹ thuật theo từng bước

### Bước 1: Thu thập dữ liệu (Web Scraping)
* **Nguồn dữ liệu:** Ưu tiên `batdongsan.vn` (cùng nguồn với bộ dữ liệu gốc) hoặc các trang rao vặt tương đương ít chặn bot (`alonhadat.com.vn`, `muaban.net`).
* **Công cụ:** `requests` + `BeautifulSoup` (ưu tiên nếu HTML tĩnh hoặc bắt API JSON qua Fetch/XHR). Chỉ dùng `Playwright`/`Selenium` nếu trang bắt buộc render bằng JS.
* **Quy trình:**
  1. Quét khoảng 10–15 trang danh sách tin rao để lưu danh sách URL (`urls.txt`).
  2. Lặp qua từng URL để bóc tách chi tiết các trường thông tin theo Schema.
  3. Thêm `User-Agent` hợp lệ và `time.sleep(1.5)` giữa các request.
  4. Lưu dữ liệu thô ra `hcm_housing_2026_raw.csv` (mã hóa `utf-8-sig`).

### Bước 2: Tiền xử lý & Làm sạch (Data Cleaning)
* **Xóa trùng lặp & Tin rác:**
  * Dùng `drop_duplicates()` loại bỏ tin đăng trùng.
  * Loại bỏ các dòng có `Price` là `"Thỏa thuận"`, `"Liên hệ"`, giá bằng 0 hoặc bị thiếu giá.
* **Chuẩn hóa đơn vị (Regex):**
  * Quy đổi toàn bộ cột `Price` về đơn vị **Tỷ VNĐ** (ví dụ: `"850 triệu"` $\rightarrow$ `0.85`, `"120 triệu/m²"` $\rightarrow$ `120 * Area / 1000`).
  * Tách số thực từ chuỗi ở các cột `Area`, `Frontage`, `Access Road`.
* **Trích xuất đặc trưng (Feature Engineering):**
  * Tách tên quận/huyện từ `Address` thành cột mới là `District` (dùng làm biến phân loại).
  * Tạo thêm biến `Price_per_m2 = Price * 1000 / Area` (đơn vị: triệu VNĐ/$m^2$) để phục vụ EDA.
* **Xử lý giá trị khuyết (Missing Values):**
  * Biến phân loại (`House Direction`, `Balcony Direction`, `Legal Status`, `Furniture State`): điền giá trị `"Unknown"` nếu bị thiếu.
  * Biến số (`Frontage`, `Access Road`, `Floors`, `Bedrooms`, `Bathrooms`): điền bằng trung vị (`median`).
* **Lưu file:** Xuất ra `hcm_housing_2026_clean.csv`.

### Bước 3: Phân tích khám phá & Trực quan hóa (EDA)
Sử dụng `matplotlib` và `seaborn` để vẽ và lưu các biểu đồ sau:
1. **Phân phối biến mục tiêu:** Histogram/KDE và Boxplot của `Price` và $\log(1 + \text{Price})$ để kiểm tra độ lệch và ngoại lai (outliers).
2. **Ma trận tương quan (Heatmap):** Thể hiện mức độ tương quan Pearson giữa các biến số với `Price`.
3. **Quan hệ tuyến tính:** Scatter plot kèm đường hồi quy (`regplot`) giữa `Area` (hoặc `Access Road`) với `Price`.
4. **So sánh theo khu vực:** Boxplot phân phối `Price` hoặc `Price_per_m2` theo từng `District`.
5. **So sánh theo tiện ích:** Biểu đồ cột/Boxplot so sánh giá trung bình theo `Legal Status` hoặc `Furniture State`.

### Bước 4: Xây dựng & Đánh giá Mô hình Hồi quy (Regression)
* **Tiền xử lý cho mô hình:**
  * Chọn lọc các đặc trưng có ý nghĩa (bỏ `Address` gốc và `Price_per_m2` để tránh *data leakage*).
  * Mã hóa biến phân loại bằng *One-Hot Encoding* (`drop_first=True`).
  * Chia tập dữ liệu `train_test_split` tỷ lệ 80/20 (kèm `random_state=42`). Có thể chạy thêm **5-Fold Cross-Validation** để đánh giá ổn định hơn do mẫu nhỏ.
* **Huấn luyện ít nhất 3 mô hình để so sánh:**
  1. `LinearRegression` (Baseline)
  2. `Ridge` hoặc `Lasso` (Kiểm soát đa cộng tuyến)
  3. `RandomForestRegressor` (Đặt `max_depth` hợp lý, ví dụ 4–6, để tránh overfitting trên 200–300 dòng)
* **Chỉ số đánh giá:** Báo cáo bảng so sánh gồm **RMSE**, **MAE**, và **$R^2$** trên tập test cho cả 3 mô hình (có thể thử nghiệm huấn luyện trên $y = \text{Price}$ và $y = \log(1 + \text{Price})$).
* **Trực quan hóa kết quả mô hình:**
  * Biểu đồ *Actual vs. Predicted* (so sánh giá trị thực và dự đoán).
  * Biểu đồ *Residuals* (phân bố phần dư).
  * Biểu đồ *Feature Importance* / hệ số hồi quy $\beta$ để giải thích yếu tố nào tác động mạnh nhất đến giá nhà.

---

## 4. Lưu ý thực thi dành cho AI Agent
* Trước khi viết script crawl chính thức, hãy kiểm tra cấu trúc HTML thực tế của trang mục tiêu (CSS selectors, cách phân trang).
* Code cần có chú thích rõ ràng bằng tiếng Việt, chạy được từ đầu đến cuối không lỗi.
* Cuối notebook/báo cáo, hãy viết ngắn gọn **3–5 gạch đầu dòng nhận xét** (insights thực tế từ dữ liệu và giới hạn của mẫu 200–300 dòng).