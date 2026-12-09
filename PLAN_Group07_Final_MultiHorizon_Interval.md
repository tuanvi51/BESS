# KẾ HOẠCH TRIỂN KHAI BẢN NÂNG CẤP ĐỒ ÁN NHÓM 07

**Đề tài:** Dự báo khoảng giá điện JEPX cho 3 ngày tiếp theo, bước 30 phút, và đánh giá rủi ro vượt biên liên quan đến vận hành BESS.  
**Bản cơ sở:** `Group07_Progress_Report.ipynb`; giữ nguyên bản progress, dự kiến tạo `Group07_Final_MultiHorizon_Interval.ipynb` khi triển khai. `JEPX_ML_Forecasting_DayAhead_24h_V9_Comprehensive.ipynb` chỉ là tài liệu tham khảo.  
**Người thực hiện nhánh này:** Lê Tuấn Vĩ (MSSV: 202417271 — Phần A); triển khai khung 5 Scaler × 5 Model để đối chiếu và tổng hợp với các thành viên.  
**Trạng thái:** Đã chỉnh kế hoạch theo yêu cầu leader và đối chiếu code progress; chưa triển khai hoặc huấn luyện notebook final.

---

## 1. Mục tiêu, phạm vi và tiêu chí hoàn thành

1. **Kế thừa progress:** giữ đúng 5 phương pháp chuẩn hóa và 5 họ mô hình, phân công A–E; tái sử dụng logic kiểm tra dữ liệu, lịch Nhật Bản, scaler, model và chẩn đoán còn phù hợp. Ghi rõ thay đổi bắt buộc do bài toán mới; không yêu cầu thứ hạng model phải giống báo cáo cũ.
2. **Đầu vào:** đúng 21 ngày hoàn chỉnh `[D-21, D-1]`, gồm 1,008 mốc 30 phút, tại một thời điểm phát hành trước ngày D. Giả định dữ liệu thị trường đến hết D-1 đã được công bố tại thời điểm đó; ghi rõ giả định khi liên hệ với lịch giao dịch thực tế.
3. **Đầu ra:** một lần suy luận sinh đủ 144 mốc cho D, D+1, D+2; mỗi mốc có dự báo điểm và ba **khoảng dự đoán** ở mức danh nghĩa 90%, 80%, 70%. Đây là khoảng cho giá trị tương lai, không phải khoảng tin cậy của tham số.
4. **Đánh giá bốn mùa:** Xuân, Hạ, Thu, Đông; báo cáo riêng từng mùa, từng chân trời và tổng hợp. Chọn chu kỳ liên tục Thu 2025 → Hạ 2026 để giữ thứ tự thời gian và đủ 365 ngày gốc dự báo.
5. **An toàn:** đo cả vượt biên từng mốc và rủi ro chỉ một mốc sai nặng trong toàn cửa sổ 144 mốc. Không suy diễn coverage 90% từng mốc thành bảo đảm 90% cho cả ba ngày hoặc bảo đảm không có sai số cực đoan.
6. **Bỏ tiêu chí tốc độ:** không dùng `Fit_Time`, thời gian train hoặc suy luận để xếp hạng, lập bảng hay kết luận so sánh model.
7. **Sản phẩm khi triển khai:** notebook có output thực, bảng dự báo/metrics, hình minh họa, pipeline đã lưu và hàm suy luận từ lịch sử có sẵn. Chuyên đề BESS hỗ trợ giải thích; mô phỏng vận hành và tiền phạt thực tế không phải điều kiện hoàn thành khi chưa có dữ liệu nghiệp vụ.

---

## 2. Kế thừa và đối chiếu với code progress

### 2.1. Những thành phần giữ nguyên

| Thành phần | Cơ sở trong progress và nguyên tắc kế thừa |
|---|---|
| Dữ liệu | `jepxSpot.csv`, target `System Price Yen/kWh`, các cột giá vùng và khối lượng đang dùng |
| Kiểm tra dữ liệu | `validate_market_grid` và kiểm tra riêng `NaN`/`inf` như progress; không gán kiểm tra giá trị hữu hạn cho hàm nếu chưa bổ sung vào hàm |
| Lịch | 6 biến sin/cos và 4 cờ; giữ cách xác định ngày lễ, Obon, Nenmatsu-Nenshi, solar window P20–P28, evening peak P34–P40 |
| Scaler | `StandardScaler`; `MinMaxScaler(clip=False)`; `RobustScaler`; `PowerTransformer(method="yeo-johnson", standardize=True)`; `DecimalScaler` theo Scikit-Learn API của progress |
| Phạm vi scale | Chỉ scale biến liên tục; biến lịch passthrough, target giữ đơn vị Yen/kWh; fit mọi tham số tiền xử lý trên train tương ứng |
| Model | `Ridge`, `KNeighborsRegressor`, `Nystroem(kernel="rbf") + LinearSVR`, `RandomForestRegressor`, `LGBMRegressor` |
| Baseline | Giữ cả ba: ngày trước, tuần trước và trung bình 50/50 hai baseline |
| Tái lập | Seed chính 42, ghi phiên bản môi trường, giữ cấu hình gốc để giải thích khác biệt |

### 2.2. Bước đối chiếu trước khi nâng cấp

- Tái hiện dự báo một ngày với **26 đặc trưng và cách tính rolling gốc**, split cũ: Train `2022-01-09`–`2026-04-27`, Validation `2026-05-05`–`2026-07-03`, Test `2026-07-11`–`2026-10-08`. Mặc định chỉ fit lại **5 cấu hình đại diện đã chọn bằng validation của progress**, không chạy lại toàn bộ grid 25 tổ hợp trong notebook final.
- Lấy đúng bảng `best_per_model` và cấu hình đầy đủ từ cell 22/các cell model của progress, không chọn lại bằng test hoặc số Val_MAE đã làm tròn. Các MAE/RMSE bên dưới là **output progress đã lưu**, không phải kết quả chạy lại trong lần sửa plan này:

| Model | Scaler đại diện progress | Cấu hình chính đã lưu | Test MAE / RMSE đã lưu |
|---|---|---|---|
| Ridge | `P3_Robust` | `alpha=1000` | `2.924 / 4.024` |
| KNN | `P4_YeoJohnson` | `k=60`, `weights="distance"` | `3.312 / 4.552` |
| SVR | `P2_MinMax` | `gamma=(1/26)*0.25`, `C=20`, `m=300`, `epsilon=0.2` | `2.776 / 3.839` |
| RF | `P1_Standard` | `100 trees`, `depth=12`, `min_samples_leaf=20`, `max_features=0.8` | `2.916 / 4.132` |
| LightGBM | `P2_MinMax` | `num_leaves=15`, `n_estimators=150`, tham số cố định gốc | `2.830 / 3.935` |

- Bước tái hiện giữ toàn bộ tham số gốc, gồm seed 42, SVR `max_iter=2000`, `tol=1e-3`, target không scale; không áp chính sách hội tụ final vào bước này rồi kỳ vọng kết quả giống hệt. Tách namespace/hàm hoặc cấu trúc kết quả để không lẫn feature list, scaler, split và model với bài toán final. Chỉ mở rộng tái hiện nếu có sai khác cần điều tra; không cam kết thời gian chạy khi chưa đo trên môi trường thực tế.
- Đối chiếu MAE/RMSE, dự báo và nhận xét với output progress đã lưu. Sai khác phải được truy vết theo thư viện, seed, cấu hình hoặc xử lý dữ liệu; ghi độ lệch thực tế và ảnh hưởng, không tự đặt kết quả là tương đương.
- Giữ bước này tách khỏi benchmark final. Lập bảng thay đổi: 26 → 34 đặc trưng, rolling theo ngày gốc, 1 → 3 chân trời, split mới, khoảng dự đoán, bổ sung tuning RF/epsilon SVR và thang đo an toàn. Khi cần giải thích chênh lệch lớn, đối chiếu từng thay đổi trên dữ liệu phát triển, không điều chỉnh theo test final.
- Các ngày test final đã từng xuất hiện trong train/validation/test của progress. Kết quả final là **backtest theo giao thức mới trên dữ liệu đã từng được nghiên cứu**, không mô tả là kiểm thử trên dữ liệu hoàn toàn chưa từng sử dụng. Việc áp dụng thực tế cần một giai đoạn tương lai độc lập.

---

## 3. Dữ liệu, cửa sổ 21 ngày và ba chân trời

### 3.1. Nguồn và lưới thời gian

- Dùng khung dữ liệu của progress: `2022-01-01` → `2026-10-08`, 1,742 ngày × 48 chu kỳ = 83,616 bản ghi. Kiểm tra lại lưới, trùng lặp, thiếu ngày, kiểu dữ liệu và giá trị hữu hạn khi chạy notebook.
- Dùng ngày/giờ giao hàng theo Nhật Bản (JST); `PeriodID` 1–48 tương ứng các mốc 30 phút, tránh lệch ngày do timezone máy chạy.
- Ngưỡng dưới `0.01 Yen/kWh` dùng theo miền giá của bài toán/progress; kiểm tra dữ liệu và căn cứ thị trường trước khi áp dụng. Nếu dữ liệu vi phạm, kiểm tra lại giả định, không âm thầm sửa giá thật.

### 3.2. Mẫu dữ liệu và kiến trúc dự báo trực tiếp

- Mỗi mẫu có khóa `(forecast_origin=D, horizon_day=h, PeriodID=p)`, ngày đích `T_h=D+(h-1)`, nhãn `y=price(T_h,p)`.
- Mọi đặc trưng thị trường lấy từ **cùng khối 21 ngày `[D-21,D-1]`** cho cả h=1,2,3. Biến lịch tính theo ngày đích T_h và PeriodID p.
- Với mỗi `(Scaler, Model)`, huấn luyện **ba regressor độc lập** `f_1`, `f_2`, `f_3`, mỗi regressor dùng 48 hàng/ngày gốc để dự báo 48 mốc của một ngày đích. Có thể dùng chung preprocessor fit trên đầu vào train; không gộp các chân trời thành hàng trùng nhau thiếu biến phân biệt.
- Đây là dự báo trực tiếp: `f_2`, `f_3` không nhận giá thật hoặc dự báo được cập nhật của D/D+1. Ba ngày được xuất cùng một lần từ dữ liệu chốt tại D-1.
- 34 đặc trưng là bản tóm tắt có thiết kế từ khối 1,008 mốc; model không nhận nguyên chuỗi 1,008 giá dưới dạng tensor.

### 3.3. Danh sách 34 đặc trưng và thay đổi rolling

**24 biến liên tục (`CONT_COLS`):**

- 16 tên biến kế thừa progress:
  - `lag_48`, `lag_96`, `lag_144`, `lag_336`: giá tại cùng p của D-1, D-2, D-3, D-7; tên lag hiểu theo **ngày gốc D**, không theo ngày đích T_h.
  - `roll_mean_24h`, `roll_std_24h`: thống kê trên toàn bộ 48 giá của D-1.
  - `roll_mean_7d`, `roll_std_7d`: thống kê trên toàn bộ 336 giá của `[D-7,D-1]`.
  - `prev_day_mean`, `prev_day_max`, `prev_day_min`: tóm tắt D-1.
  - `bid_imbalance_lag48`, `vol_contracted_lag48`, `spread_Tokyo_lag48`, `spread_Kansai_lag48`, `spread_Kyushu_lag48`: giữ công thức progress, lấy tại `(D-1,p)`.
- 8 biến mở rộng:
  - `lag_672`, `lag_1008`: giá tại `(D-14,p)`, `(D-21,p)`.
  - `roll_mean_14d`, `roll_std_14d`, `roll_mean_21d`, `roll_std_21d`: thống kê trên 14 hoặc 21 ngày hoàn chỉnh kết thúc D-1.
  - `trend_7d_vs_21d = roll_mean_7d - roll_mean_21d`.
  - `roll_q90_21d`: phân vị 90% trên toàn bộ 1,008 giá của `[D-21,D-1]`.

**10 biến lịch (`CYC_COLS + BIN_COLS`):** `sin_period`, `cos_period`, `sin_dow`, `cos_dow`, `sin_month`, `cos_month`, `is_weekend`, `is_holiday`, `is_solar_window`, `is_evening_peak`; giữ công thức progress, tính theo T_h.

Std dùng `ddof=1`; `roll_q90_21d` dùng `np.quantile(..., method="linear")`. Quy tắc phân vị Q90 cho SpikeMAE và Q95 của các metric cũng dùng `method="linear"`, riêng conformal dùng order statistic tại Mục 6.3. Thống kê theo ngày gốc được lặp cho 48 PeriodID và ba chân trời.

`roll_mean_24h` trùng `prev_day_mean` theo định nghĩa mới; giữ để truy vết progress và ghi nhận dư thừa. Sau cùng phép scale, hai cột này đóng góp **gấp đôi phần khoảng cách bình phương của một cột đơn** trong Euclid của KNN và đầu vào RBF của SVR; không phải gấp đôi toàn bộ khoảng cách. Split/gain importance của RF/LightGBM có thể bị phân tán hoặc dồn vào một cột do chọn split/tie-breaking, **không bảo đảm chia đều 50/50**. Khi diễn giải, báo tổng importance của cặp bên cạnh từng cột; không coi là hai nguồn thông tin độc lập hoặc tự bỏ cột theo test.

**Không dùng `shift(48).rolling(1008)` để biểu diễn cửa sổ mới.** Tại PeriodID 1 của D, phép này lấy từ 00:30 ngày D-22 tới 00:00 ngày D-1, nằm ngoài `[D-21,D-1]`. Cần trích khối ngày hoàn chỉnh trước khi tổng hợp. Đây là thay đổi có chủ đích; rolling cũ chỉ giữ ở bước tái hiện Mục 2.2.

Ngày gốc có đủ lịch sử và nhãn ba ngày: **`2022-01-22` → `2026-10-06`**. Suy luận thực tế không đòi nhãn tương lai có sẵn.

### 3.4. Kiểm toán thông tin đầu vào

Hàm dự kiến `audit_causal_leakage_multihorizon` kiểm tra cả ba chân trời và đủ 48 mốc:

1. Làm nhiễu mọi cột thị trường từ D trở đi: X tại ngày gốc D không đổi.
2. Làm nhiễu mọi cột thị trường **trước D-21**: X tại D không đổi.
3. Chỉ cung cấp đúng khối `[D-21,D-1]` cùng lịch tương lai biết trước: X bằng X xây từ dữ liệu đầy đủ, không cần giá thật D–D+2.
4. Đối chiếu lag ở mốc đầu/cuối ngày với giá nguồn; thay đổi trong cửa sổ phải tác động đúng đặc trưng liên quan, tránh audit đạt do lấy nhầm hoặc trả ma trận rỗng.
5. Kiểm tra shape, khóa mẫu và giá trị hữu hạn trước so sánh; dùng tolerance như progress (`rtol=1e-10`, `atol=1e-9`) và báo `max_diff` thực tế.

---

## 4. Tách tuning, calibration và backtest bốn mùa

### 4.1. Giai đoạn phát triển trước calibration mùa đầu

Tất cả khoảng ngày dưới đây chỉ **ngày gốc D**; nhãn mỗi gốc kéo dài tới D+2.

| Tập | Ngày gốc | Vai trò |
|---|---|---|
| `Train_Tune` | `2022-01-22` → `2025-01-28` | Fit scaler, regressor và thang biến động từng ứng viên |
| Gap | `2025-01-29` → `2025-01-31` | Loại mẫu theo ngày gốc; nhãn train cuối là 30/01, trước Cal_Tune |
| `Cal_Tune` | `2025-02-01` → `2025-04-01` (60 ngày) | Tính phân vị phần dư riêng từng ứng viên/chân trời |
| Gap | `2025-04-02` → `2025-04-04` | Nhãn Cal_Tune cuối là 03/04, trước Val_Tune |
| `Val_Tune` | `2025-04-05` → `2025-06-26` (83 ngày) | Đánh giá điểm/khoảng/an toàn và chọn cấu hình; nhãn cuối là 28/06 |

- Mỗi ứng viên fit trên `Train_Tune`, tạo khoảng bằng `Cal_Tune`, rồi đánh giá trên `Val_Tune`. Không dùng MAE/calibration loss trên `Cal_Tune` làm tiêu chí chọn cấu hình.
- Chọn một cấu hình chung ba chân trời của mỗi `(Scaler, Model)` theo Mục 7.4; đóng băng grid, quy tắc lựa chọn, seed, ngưỡng và cách hiệu chuẩn trước `Calibration_Thu` bắt đầu 30/06/2025. Nhãn tuning không trùng calibration mùa đầu.
- `Val_Tune` có Xuân và đầu Hạ; không mô tả là đại diện đủ bốn mùa. Báo thêm từng khối tháng validation để phát hiện bất ổn; giữ nguyên giao thức khi đi qua bốn mùa test.
- Kiểm tra độ lệch chế độ giá và phần dư giữa `Cal_Tune`–`Val_Tune`, báo coverage/độ rộng theo tháng. Thống kê giá thô có thể gợi ý khác biệt biến động nhưng không chứng minh thứ tự biến động phần dư của mọi model. `Val_Tune` chỉ có 83 ngày gốc nên window miss rate thay đổi theo bước `1/83 ≈ 1.20` điểm phần trăm; không diễn giải khác biệt một cửa sổ thành ưu thế ổn định.

### 4.2. Backtest với refit theo mùa

Với S là ngày gốc đầu tiên của test mùa:

- `Cal_end = S - 4 ngày`, `Cal_start = Cal_end - 59 ngày`: đúng 60 ngày gốc calibration.
- `Train_start = 2022-01-22`, `Train_end = Cal_start - 4 ngày`.
- Có **3 ngày gốc bị loại** giữa train–cal và cal–test. Kiểm tra `max_target_date(Train) < Cal_start` và `max_target_date(Cal) < S`; không chỉ kiểm tra khoảng cách ngày gốc.
- Fit lại scaler, ba regressor và thang biến động trên `Train_s` bằng cấu hình đóng băng; tính phân vị trên `Cal_s`. Giữ nguyên model/scaler/thang biến động/phân vị suốt test của mùa đó.
- Mỗi ngày test được dùng các giá thực đã biết tới D-1 để tạo cửa sổ mới. Không refit hoặc thêm nhãn test vào calibration trong cùng mùa. Đây là dự báo cuốn chiếu hàng ngày với **refit theo mùa**, không phải cập nhật model hàng ngày.

| Mùa | Test theo ngày gốc D | Số ngày | `Train_s` kết thúc | `Calibration_s` | Nhãn Cal cuối |
|---|---|---:|---|---|---|
| Thu 2025 | `2025-09-01` → `2025-11-30` | 91 | `2025-06-26` | `2025-06-30` → `2025-08-28` | `2025-08-30` |
| Đông 2025–2026 | `2025-12-01` → `2026-02-28` | 90 | `2025-09-25` | `2025-09-29` → `2025-11-27` | `2025-11-29` |
| Xuân 2026 | `2026-03-01` → `2026-05-31` | 92 | `2025-12-24` | `2025-12-28` → `2026-02-25` | `2026-02-27` |
| Hạ 2026 | `2026-06-01` → `2026-08-31` | 92 | `2026-03-26` | `2026-03-30` → `2026-05-28` | `2026-05-30` |

**Nguyên tắc thông tin:** cửa sổ đầu vào calibration/test được phép dùng lịch sử đã có trong train; chồng lấn lịch sử này không tự nó là leakage. Không cần embargo 21 ngày chỉ để tách cửa sổ lịch sử. Dữ liệu test mùa trước được phép vào train/cal mùa sau khi đã trở thành quá khứ theo lịch cố định; không dùng kết quả test để thay cấu hình, seed hoặc phương pháp.

**Đếm và chia mùa:** 365 ngày gốc × 144 = **52,560 hàng dự báo mỗi tổ hợp**, mỗi hàng có ba khoảng. Nhiều hàng cùng thời điểm đích nhưng khác ngày gốc/chân trời; không coi là 52,560 quan sát độc lập. Bảng chính gán mùa theo D, nên hai ngày đích cuối mùa có thể sang mùa kế tiếp; lưu thêm mùa ngày đích để phân tích biên mùa. EDA giá giao hàng dùng ranh giới mùa lịch và được phân biệt với chỉ số backtest.

**Đoạn dữ liệu cuối:** không bổ sung ngày gốc từ `2026-09-01` đến hết dữ liệu `2026-10-08` vào benchmark chính để giữ đúng một chu kỳ bốn mùa 365 ngày, không lặp một phần mùa Thu. Tuy vậy giá giao hàng 01–02/09 vẫn là nhãn D+1/D+2 của các ngày gốc cuối tháng 8; không mô tả cả 38 ngày là dữ liệu hoàn toàn chưa dùng. Đoạn cuối còn thuộc test cũ ở bước đối chiếu progress và không được gọi là holdout độc lập mới hoặc dùng để chọn lại model final.

**Giới hạn:** chênh lệch bốn mùa đồng thời phản ánh thị trường, lượng dữ liệu train và model refit; không quy toàn bộ cho tác động mùa. EDA test dùng mô tả sau khi chốt thiết kế; không dùng để chọn lại đặc trưng, ngưỡng hay lịch chia tập.

---

## 5. Năm nhánh chuẩn hóa và tuning năm họ mô hình

### 5.1. Phân công và nguyên tắc

| Nhánh | Thành viên | Scaler phụ trách | Model phụ trách |
|---|---|---|---|
| A | Lê Tuấn Vĩ | `P1_Standard` | `M1_Ridge` |
| B | Lê Thành An | `P2_MinMax` | `M2_KNN` |
| C | Vũ Minh Tuấn | `P3_Robust` | `M3_SVR` |
| D | Đỗ Xuân Quý | `P4_YeoJohnson` | `M4_RF` |
| E | Trần Nguyễn Quốc Quân | `P5_Decimal` | `M5_LGBM` |

Vẫn chạy đủ ma trận 5×5, không giới hạn model với scaler của người phụ trách. Ứng viên dùng cùng tập/ngày/chân trời. Grid kế thừa progress và bổ sung có kiểm soát; không mở rộng sau khi xem test.

### 5.2. Grid và cấu hình

- **Ridge:** `alpha ∈ {0.001,0.01,0.1,1,10,100,1000}` như progress. Giải thích scale tác động phạt L2: **Ridge nói chung không bất biến khi co giãn riêng từng đặc trưng**, kể cả tuning một alpha chung. Yeo-Johnson còn thay đổi quan hệ phi tuyến. Không kế thừa phát biểu “bất biến affine” như kết luận đúng.
- **KNN:** `k ∈ {5,10,15,20,30,45,60}` như progress; mở rộng `weights ∈ {"distance","uniform"}`. Giữ Euclid và xử lý đúng khoảng cách 0. Chẩn đoán đóng góp khoảng cách của 24 biến liên tục so với 10 biến lịch, tỷ lệ láng giềng trùng lịch trên train/validation để **kiểm tra giả thuyết** biến nào áp đảo; không đặt trước kết luận MinMax/Decimal làm model sụp đổ.
- **Nyström RBF + LinearSVR:** giữ tìm kiếm theo giai đoạn của progress. Với `d=34`, quét `gamma=(1/d)×{1/256,1/64,1/16,1/4,1,4}` và `C ∈ {0.5,2,20}` ở `n_components=100`, `epsilon=0.2`; chọn cặp bằng validation theo quy tắc chung. Sau đó xét `n_components ∈ {100,300,500}` và `epsilon ∈ {0.05,0.1,0.2}` với cặp đã chọn. Giữ `loss="epsilon_insensitive"`, target không scale, `tol=1e-3`, seed 42; chính sách hội tụ thống nhất ở Mục 5.3. Bước tái hiện progress dùng d=26 và cấu hình gốc.
- **Random Forest:** giữ `n_estimators=100`, `max_features=0.8`, seed 42 và cách dùng CPU của progress; bổ sung `max_depth ∈ {8,12,18}`, `min_samples_leaf ∈ {5,10,20}`, gồm cấu hình gốc `(12,20)`. Kiểm tra độ nhạy scaler với cùng cấu hình/seed: cây dựa vào thứ tự nên thường ít nhạy với biến đổi đơn điệu tăng, nhưng số học, ngưỡng chia và cấu hình được chọn có thể làm dự báo khác; không assert bằng nhau tuyệt đối.
- **LightGBM:** giữ `num_leaves ∈ {15,31,63}`, `n_estimators ∈ {50,100,150,300,450,600}` và tham số cố định progress: `learning_rate=0.05`, `subsample=0.8`, **`subsample_freq=1`**, `colsample_bytree=0.8`, `reg_alpha=1.0`, `reg_lambda=1.0`, seed 42. Giữ cách đánh giá các số cây từ mô hình fit tới số cây tối đa. Kiểm tra 5 seed `{0,1,2,3,42}` trên cấu hình đã chọn để mô tả ổn định; không chọn seed theo test hoặc chỉ báo seed đẹp nhất.

Giữ chẩn đoán Raw cho RF/LightGBM khi cần như progress; đánh dấu đối chứng bổ trợ ngoài 5×5. Feature importance phải ghi phương pháp và không được coi là quan hệ nhân quả.

### 5.3. Hội tụ, tái sử dụng phép tính và checkpoint

- Với `loss="epsilon_insensitive"`, chốt `LinearSVR(dual=True)` để dùng solver được hỗ trợ. Bản scikit-learn 1.9.1 trong môi trường có mặc định `dual="auto"`; không nhầm mặc định API là True hoặc đổi sang `dual=False` với loss này. Không tự đổi loss hay scale y để vượt qua cảnh báo vì sẽ thay bài toán progress. Tham khảo [LinearSVR — scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVR.html).
- Mọi fit final (tuning và refit) bắt đầu `max_iter=5000`; nếu gặp `ConvergenceWarning`, fit lại từ đầu cùng dữ liệu, ánh xạ, tham số và seed với `max_iter=20000`, sau đó `50000` nếu vẫn cảnh báo. Giữ `tol=1e-3`; lưu ngân sách đã dùng, `n_iter_` và trạng thái từng chân trời, không chọn lần chạy theo score đẹp nhất. Nếu vẫn chưa hội tụ, đánh dấu không hợp lệ; ứng viên ba chân trời chỉ hợp lệ khi cả ba đạt. Nếu refit một mùa thất bại sau ngân sách tối đa, báo thiếu kết quả của cặp đó, không âm thầm đổi cấu hình, seed hoặc loại mùa khó khỏi trung bình cả năm.
- Cache phép fit/transform Nyström theo `(split_id, scaler_config, horizon_day, gamma, n_components, seed, feature_schema, fingerprint_dữ_liệu)` để dùng lại cho C/epsilon và các lần retry. Mỗi ánh xạ chỉ fit trên train; cal/val/test chỉ transform. Không cắt lát ánh xạ m=500 để coi là ánh xạ m=100 tương đương; không dùng cache từ mùa khác hoặc dữ liệu đã đổi.
- KNN tìm tối đa 60 láng giềng một lần cho mỗi `(split, scaler, horizon, tập dự báo)`, sau đó cắt theo k và tính weights uniform/distance như progress. Giữ nguyên backend, thứ tự dữ liệu và quy tắc khoảng cách 0/ties; đối chiếu mẫu với `KNeighborsRegressor` cùng cấu hình để xác nhận tương đương.
- Lưu checkpoint cấu hình, score và trạng thái sau mỗi giai đoạn tuning/cặp model/mùa; resume chỉ khi fingerprint dữ liệu, code, schema, thư viện, seed và cấu hình khớp. Kết quả chưa đủ không được gộp như kết quả hoàn chỉnh. Đây là quản lý thực thi, không đưa thời gian chạy vào tiêu chí so sánh hoặc hứa mốc thời gian chưa được đo.

---

## 6. Khoảng dự đoán 90%, 80%, 70% và baseline

### 6.1. Phương pháp và giới hạn bảo đảm

Áp dụng **split conformal bất đối xứng với phần dư chuẩn hóa theo PeriodID** cho 25 tổ hợp và ba baseline. Chuẩn hóa cục bộ ở đây là chia phần dư cho thang biến động theo giờ; không gọi là trọng số độ gần của mẫu calibration hoặc cập nhật thích nghi theo thời gian.

Split conformal chuẩn có bảo đảm coverage dưới giả định exchangeability phù hợp; chuỗi giá điện có tự tương quan và drift nên không mặc nhiên đáp ứng. Đồ án báo **coverage thực nghiệm ngoài mẫu** của giao thức đã chốt. Mức 90% từng mốc không bảo đảm bao phủ đồng thời 144 mốc hoặc không có cú sốc ngoài khoảng. Tham khảo [Conformal Prediction Beyond Exchangeability](https://www.stat.berkeley.edu/~ryantibs/papers/nexcp.pdf).

### 6.2. Thang biến động chỉ dùng train

- Chốt một cách tính chung: tại mỗi p, tính std (`ddof=1`) của sai phân hai ngày liên tiếp `price(d,p)-price(d-1,p)`; cả hai ngày nằm trong phạm vi ngày gốc train tương ứng.
- `sigma_p = max(0.5, std_diff_p)` (Yen/kWh), kiểm tra hữu hạn và đủ mẫu. Dùng chung thang này cho ba chân trời và mọi model trong cùng split; mỗi chân trời có phân vị phần dư riêng.
- Không dùng residual fit trên chính train như ước lượng duy nhất của sai số ngoài mẫu. Không khẳng định trước đêm luôn hẹp hơn giờ cao điểm; kiểm tra hồ sơ sigma_p thực tế. Thang này cố định theo giờ trong mỗi mùa, không tự thích nghi theo từng ngày.

### 6.3. Hiệu chuẩn bằng thứ hạng mẫu

Với từng model và chân trời h, dùng n hàng calibration (60×48=2,880):

$$r_i=(y_i-\hat y_i)/\sigma_{p(i)},\qquad r_{(1)}\le\cdots\le r_{(n)}.$$

Với `alpha ∈ {0.10,0.20,0.30}`:

$$k_L=\lfloor(n+1)\alpha/2\rfloor,\qquad k_U=\lceil(n+1)(1-\alpha/2)\rceil,$$
$$q_L=r_{(k_L)},\qquad q_U=r_{(k_U)}.$$

- Đây là thứ hạng **1-based**; cài đặt phải chuyển đúng chỉ số mảng. Quy ước biên `r_(0)=-inf`, `r_(n+1)=+inf`; không clip chỉ số tùy tiện để tạo khoảng hữu hạn. Với kích thước calibration hiện tại, sáu cận đều có thứ hạng hữu hạn; kiểm tra trước khi sinh output.
- Không dùng `np.quantile` nội suy mặc định thay cho order statistic trên. Quy tắc phân vị đặc trưng/metric và quy tắc conformal là hai việc khác nhau.
- Phần dư có dấu cho phép hai biên khác nhau theo phân phối sai số; không mặc định bất đối xứng luôn bảo vệ đuôi trên tốt hơn cách khác.

### 6.4. Sinh khoảng và kiểm tra lồng nhau

$$L_{1-\alpha,t}=\max(0.01,\hat y_t+q_L\sigma_{p(t)}),$$
$$U_{1-\alpha,t}=\max(L_{1-\alpha,t},\hat y_t+q_U\sigma_{p(t)}).$$

Giữ dự báo điểm thô của regressor để đối chiếu progress; nó không nhất thiết là median hoặc nằm trong mọi khoảng bất đối xứng. Kiểm tra toàn bộ output:

`0.01 <= L_90 <= L_80 <= L_70 <= U_70 <= U_80 <= U_90`.

### 6.5. Ba baseline kế thừa progress

- `Naive_LastDay`: dùng `(D-1,p)` cho cả ba chân trời.
- `Naive_LastWeek`: dùng `(D-7,p)`, `(D-6,p)`, `(D-5,p)` cho D, D+1, D+2.
- `Naive_Blend`: trung bình 50/50 hai baseline, không tuning trọng số theo test.

Mỗi baseline hiệu chuẩn riêng theo chân trời trên cùng calibration và cùng sigma_p. Baseline không nhân bản theo năm scaler.

---

## 7. Thang đo và quy tắc lựa chọn mô hình

### 7.1. Độ chính xác và hiệu chuẩn khoảng

Tính cho từng mức 90/80/70, từng chân trời, từng mùa và toàn năm:

- **PICP:** tỷ lệ giá thật nằm trong khoảng; báo độ lệch có dấu và trị tuyệt đối so với danh nghĩa. Báo tỷ lệ lọt biên dưới/trên và theo PeriodID/nhóm giờ để tránh trung bình che vùng rủi ro.
- **MPIW:** trung bình `U-L`; đọc cùng coverage và vượt biên, không coi khoảng hẹp nhất luôn tốt nhất.
- **Interval Score / Winkler:**
  $$IS_{\alpha,t}=(U_t-L_t)+\frac{2}{\alpha}(L_t-y_t)\mathbb I(y_t<L_t)+\frac{2}{\alpha}(y_t-U_t)\mathbb I(y_t>U_t).$$
  Càng thấp càng tốt, dùng đúng alpha. Đây là thang điểm thống kê, không phải công thức tiền phạt.
- **Mean Pinball Loss:** tính sáu cận phân vị `{0.05,0.10,0.15,0.85,0.90,0.95}`. **Không gọi là CRPS đầy đủ** vì thiếu thông tin phân phối, nhất là vùng trung tâm.
- **Quan hệ hai score:** dùng pinball chuẩn không nhân 2, `PB_tau(y,q)=(tau-I(y<q))*(y-q)`. Khi đó `PB_(alpha/2)(y,L)+PB_(1-alpha/2)(y,U)=(alpha/2)*IS_alpha`. Vì vậy trung bình sáu pinball bằng `(0.10*IS_90+0.20*IS_80+0.30*IS_70)/12`, còn `Mean_Interval_Score=(IS_90+IS_80+IS_70)/3` đặt trọng số bằng nhau cho ba mức. Hai score liên quan đại số, không phải hai bằng chứng độc lập; mean pinball có trọng số tương đối 1:2:3 trên các IS này. Công bố quy ước để tránh nhầm thư viện dùng quantile score bằng 2×pinball. Tham khảo [Interval score — scoringutils](https://epiforecasts.io/scoringutils/reference/interval_score.html).
- **Điểm bổ trợ:** MAE, RMSE, MaxAE, Q95_AE, Bias, FSS_Day so với baseline ngày trước cùng chân trời, SpikeMAE và Spearman theo mỗi đường 48 mốc của từng ngày gốc/chân trời. Ngưỡng spike Q90 lấy từ train tương ứng; báo số điểm spike. Chuỗi hằng làm Spearman không xác định hoặc tập con spike rỗng phải báo NA và số mẫu hợp lệ, không thay bằng 0.

### 7.2. Vượt biên tại từng mốc 30 phút

Với khóa `t=(D,h,p)`, định nghĩa trên khoảng 90%:

$$e_t=\max(0,L_{90,t}-y_t,y_t-U_{90,t}).$$

1. **Max_Exceedance:** `max(e_t)`, kèm ngày gốc, thời điểm đích, chân trời, giá thật và hai cận ở mốc xấu nhất.
2. **RMS_Exceedance:** `sqrt(mean(e_t**2))`, nhấn mạnh cú lệch lớn; không đồng nhất với tiền phạt bình phương khi chưa có bằng chứng nghiệp vụ.
3. **CVaR95_Exceedance:** trung bình đuôi 5% xấu nhất của **toàn bộ** e_t, kể cả 0. Khi 0.05N không nguyên, dùng trọng số phân số ở phần tử ranh giới để lấy đúng khối lượng 5%; không lấy `mean(e[e>=quantile(e,.95)])` vì ties làm sai kích thước đuôi.
4. **Severe_Miss_Rate_tau:** tỷ lệ `e_t > tau`, báo số mốc và mẫu số. Hai ngưỡng khảo sát cố định `tau=5` và `10 Yen/kWh`; tách thêm vượt biên trên/dưới, chưa gán phía nào đắt hơn khi thiếu nghiệp vụ.

Ngưỡng 5/10 là **quy ước kỹ thuật để khảo sát**, chưa phải ngưỡng doanh nghiệp xác nhận. Không quy đổi thành tiền thiệt hại hoặc tuyên bố bảo đảm an toàn tương lai.

### 7.3. An toàn của một lần phát hành đủ 144 mốc

Với từng ngày gốc D:

$$M_D=\max_{h\in\{1,2,3\},p\in\{1,\ldots,48\}}e_{D,h,p}.$$

- **Window_Severe_Miss_Rate_tau:** tỷ lệ ngày gốc có `M_D > tau` (5,10); trả lời nguy cơ một lần dự báo ba ngày có ít nhất một mốc sai nặng.
- **Q95_Window_Max_Exceedance** và **Max_Window_Exceedance:** phân vị 95% và max của M_D.
- **Longest_Severe_Run_tau:** số mốc liên tiếp dài nhất có `e > tau` trong từng đường 144 mốc sắp theo thời gian đích; báo max và phân vị 95% qua các ngày gốc. Không ghép các ngày gốc khác nhau thành một đường thực thi giả định.
- **Window_Coverage_90:** tỷ lệ cửa sổ có cả 144 giá thật nằm trong khoảng 90%; chỉ là thống kê bổ sung, không đặt mục tiêu mặc định bằng 90%.

Báo từng mùa và **mùa xấu nhất**, bên cạnh cả năm. Tổng hợp cả năm dùng đúng số hàng/ngày gốc; không lấy trung bình bốn mùa không trọng số. Max, CVaR và phân vị phải tính lại từ dữ liệu gộp, không trung bình các giá trị từng mùa.

### 7.4. Quy tắc chọn cấu hình trước test

Áp dụng cho từng ứng viên `(Scaler, Model, hyperparameters)` trên `Val_Tune`, dùng khoảng từ `Cal_Tune`:

1. Kiểm tra hợp lệ: hội tụ, đủ dự báo, hữu hạn và khoảng lồng nhau. Cấu hình không hợp lệ bị loại, ghi lý do.
2. Điều kiện coverage ban đầu: `PICP_90 >= 0.87` ở **từng chân trời** (`coverage_tolerance=0.03`). Đây là dung sai kỹ thuật định trước, không phải chứng nhận thống kê hoặc yêu cầu doanh nghiệp; vẫn báo coverage cả ba mức.
3. Trong nhóm đạt, **tiêu chí chính là `Mean_Interval_Score`**, trung bình đồng đều ba mức và 144 mốc/ngày gốc trên toàn bộ `Val_Tune`; score này cùng tính độ rộng và phạt khi vượt biên. Thứ tự từ điển: `Mean_Interval_Score` → `RMS_Exceedance` → `Q95_Window_Max_Exceedance` → `MPIW_90` → `MAE`, càng thấp càng tốt. Dùng số chưa làm tròn và thứ tự cấu hình cố định khi hòa hoàn toàn. Không đặt severe miss rate trước score có phạt độ rộng: một model underfit có thể sinh khoảng rất rộng và ít vượt biên mà vẫn kém hữu ích.
4. Nếu không ứng viên nào đạt coverage, báo **không có cấu hình đạt tiêu chí**. Nếu cần đại diện để benchmark, chọn theo thiếu hụt coverage lớn nhất qua ba chân trời nhỏ nhất, sau đó theo thứ tự trên. Không gọi là model an toàn hoặc nới điều kiện sau khi xem test. Nếu không có ứng viên hợp lệ, báo không chọn được model, không ép fallback.
5. Chọn một cấu hình chung ba chân trời cho mỗi cặp scaler–model, rồi một ứng viên đề xuất chính từ 25 cặp bằng cùng quy tắc. Đóng băng lựa chọn trước test; mọi cặp vẫn được đánh giá bốn mùa.

Giữ bảng an toàn riêng gồm `Window_Severe_Miss_Rate_10/5`, `Max_Exceedance`, CVaR95, RMS và các run; báo cả ứng viên đạt score tốt nhưng có cú sai nặng hoặc mùa xấu. Model được chọn theo score **không tự động được chứng nhận an toàn kinh doanh**. Chưa thêm trần severe miss rate tùy ý: nếu có giới hạn nghiệp vụ được xác nhận, phải đăng ký trước test như một cổng độc lập, không đặt trần sau khi xem kết quả.

Bảng thứ hạng test là mô tả backtest; nếu ứng viên đề xuất từ validation không tốt ở một mùa, báo đúng thất bại. Không đổi model theo mùa bằng cách nhìn trước kết quả mùa đó. Có thể nêu ứng viên tốt theo từng mùa cho nghiên cứu tiếp, nhưng không coi là chính sách đã kiểm thử độc lập.

### 7.5. Phụ thuộc thời gian và kiểm định bổ trợ

- Ưu tiên bảng/biểu đồ hiệu ứng thực tế trước p-value. Dự báo cuốn chiếu có chung ngày đích và lỗi có thể tương quan dài hơn ba ngày.
- Đăng ký trước **ba so sánh DM hai phía**: ứng viên đề xuất từ validation với từng baseline. Loss ngày gốc là `loss_D=mean_(h,p,alpha)(IS_alpha(D,h,p))`, tức trung bình ba mức trên đủ 144 mốc; xét chênh lệch loss cùng ngày gốc và gộp 365 ngày theo thời gian. Không chọn cặp dẫn đầu sau test để thay các so sánh đã định.
- Phương sai dài hạn dùng Newey–West/Bartlett: `V=gamma_0+2*sum_(k=1..L)((1-k/(L+1))*gamma_k)`, trong đó gamma_k là tự hiệp phương sai chênh lệch loss đã trừ trung bình, chuẩn hóa cùng mẫu số T. Chốt `L=min(T-1,max(7,floor(4*(T/100)^(2/9))))`, bằng **7 ngày khi T=365**. Thống kê `DM=mean(diff)/sqrt(V/T)` với p-value hai phía theo xấp xỉ chuẩn; Holm cho ba so sánh chính. Nếu thiếu ngày/ứng viên refit thất bại hoặc V không dương, báo kiểm định không hợp lệ; không tự bỏ các ngày khó.
- L=7 bao gồm lag chồng lấn và lag tuần, **không bảo đảm** hết phụ thuộc dài hơn. Đăng ký thêm độ nhạy L=14 và 28 (giới hạn T-1), trình bày cùng kết quả chính, không chọn bandwidth cho p-value nhỏ nhất. HAC và xấp xỉ DM không loại hết giới hạn do drift/refit theo mùa; p-value chỉ bổ trợ, không phải chứng nhận an toàn hoặc lợi nhuận.
- KS statistic dùng mô tả drift; p-value KS mặc định có giả định mẫu độc lập không được coi là bằng chứng xác nhận mạnh cho chuỗi nửa giờ. Kiểm định không thay thang đo an toàn hoặc chứng minh lợi nhuận BESS.

---

## 8. Tài liệu lý thuyết và liên hệ BESS

Giữ chuyên đề ngắn giải thích vì sao MAE thấp chưa đủ. Nhóm tài liệu dự kiến kế thừa plan cũ:

| Tài liệu | Vai trò và giới hạn diễn giải |
|---|---|
| Krishnamurthy et al. (2018), *Energy Storage Arbitrage Under Day-Ahead and Real-Time Price Uncertainty* | Liên hệ quyết định lưu trữ dưới bất định DA/RT; không suy ra tiền phạt JEPX |
| Sang et al. (2022), *Electricity Price Prediction for Energy Storage System Arbitrage: A Decision-focused Approach* | Phân biệt độ chính xác dự báo và chất lượng quyết định |
| Maciejowska, Serafin & Uniejewski (2024), *Probabilistic forecasting with a hybrid Factor-QRA approach: Application to electricity trading* | Dự báo xác suất và đánh giá kinh tế; không coi là bằng chứng conformal ở đây chắc chắn hiệu quả |
| Smets et al. (2025), *Value-oriented price forecasting for arbitrage strategies of Energy Storage Systems through loss function tuning* | Liên hệ chênh lệch giá liên thời gian/MPC; Spearman chỉ là chỉ báo bổ trợ |
| Fiori Maccioni et al. (2025), *A Comparative Analysis of Price Forecasting Methods for Maximizing Battery Storage Profits* | Bối cảnh so sánh model và giá trị giao dịch; kiểm tra đúng thị trường/thí nghiệm trước khi liên hệ |
| Dunbar et al. (2014), *The impact of electricity price forecast accuracy on the optimality of storage revenue* | Tác động sai số lên doanh thu; kiểm tra trích dẫn đúng kỷ yếu Renewable Power Generation Conference, không ghi nhầm bài tạp chí |

Trước báo cáo cuối: đọc thực nghiệm liên quan, xác minh tác giả/năm/venue/DOI, gắn nguồn từng nhận xét; không ghi “6 bài đã kiểm chứng đầy đủ” khi chưa hoàn tất. Không thêm thuật toán của các bài vào benchmark chỉ để tăng số model.

Nguồn nền tảng cho các điểm sửa: [Ridge — scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) và [Conformal Prediction Beyond Exchangeability](https://www.stat.berkeley.edu/~ryantibs/papers/nexcp.pdf). Phân biệt kết luận từ tài liệu với quan sát của dữ liệu nhóm.

---

## 9. Cấu trúc notebook và sản phẩm dự kiến

| Mục | Nội dung | Output chính |
|---|---|---|
| 0 | Yêu cầu leader, phân công, BESS, thời điểm phát hành | Phát biểu 21 ngày → 144 mốc, bảng kế thừa progress |
| 1 | Đối chiếu progress | Fit lại 5 cấu hình đại diện đã lưu, không chạy lại toàn grid; giải thích sai khác, tách khỏi benchmark final |
| 2 | Dữ liệu, đặc trưng, kiểm toán | Lưới thời gian, lịch split, audit, EDA bốn mùa |
| 3 | Năm scaler và chẩn đoán | Phân bố biến, đóng góp khoảng cách, nhận xét theo chứng cứ |
| 4 | Train_Tune/Cal_Tune/Val_Tune | Cấu hình 25 cặp, coverage/score/an toàn validation, lựa chọn đóng băng |
| 5 | Refit theo mùa và dự báo cuốn chiếu | Bốn mùa × ba chân trời × ba mức; 25 cặp + ba baseline |
| 6 | Phân tích mùa và an toàn cửa sổ | Fan chart, PICP/width/IS, M_D, severe-window rate, mốc sai nặng nhất |
| 7 | Nhận xét, kiểm định, hạn chế | Mùa xấu nhất, đánh đổi coverage–width–tail risk, giới hạn dữ liệu và nghiệp vụ |
| 8 | Lưu pipeline và suy luận | Một lần xuất đủ 144 mốc từ lịch sử D-1, không cần nhãn tương lai |

- Hình lưu trong `figures_final/`. Fan chart dùng ngày gốc theo quy tắc trước khi xem sai số (ngày 15 tháng đầu mỗi mùa); thêm ví dụ **cửa sổ sai nặng nhất** từng mùa, ghi cách chọn để tránh chỉ chọn hình đẹp.
- `predictions_final` có tối thiểu `forecast_origin`, `target_datetime`, `horizon_day`, `PeriodID`, `origin_season`, `target_season`, `Scaler`, `Model`, `y_pred`, `L_70`, `U_70`, `L_80`, `U_80`, `L_90`, `U_90`. Backtest thêm `y_true`; suy luận thực tế không đòi cột này.
- Lưu metrics theo mùa/chân trời/mức và cửa sổ, đủ khóa truy vết mốc vượt biên, không chỉ lưu bảng tổng hợp.
- Lưu preprocessor, thứ tự đặc trưng, ba regressor, sigma_p, phân vị theo chân trời/mức, ngày cắt dữ liệu và phiên bản thư viện. Snapshot từng mùa phản ánh lịch fit mùa đó; không dùng snapshot tương lai sửa dự báo quá khứ.
- Hàm dự kiến `predict_next_3_days(history, forecast_origin, artifact)` kiểm tra đủ khối 21 ngày, lịch và schema rồi xuất 144 mốc; thiếu/sai dữ liệu báo lỗi rõ, không điền giá tương lai.
- Ví dụ suy luận dùng **snapshot Hạ 2026 của ứng viên đề xuất từ validation**, là snapshot mới nhất trong bốn mùa; ngày gốc cố định `D=2026-06-15`, chỉ đưa lịch sử `2026-05-25`–`2026-06-14`, xuất các mốc 15–17/06. Ẩn hoàn toàn nhãn tương lai khỏi lời gọi, sau đó đối chiếu với các hàng backtest cùng khóa. Snapshot phải fit/hiệu chuẩn xong trước D; nếu ứng viên refit thất bại thì báo ví dụ chưa thực hiện được, không chọn model khác dựa vào test.

---

## 10. Kế hoạch kiểm chứng khi triển khai

1. **Kế thừa:** chạy đối chiếu progress, ghi sai khác thực tế; giữ nguyên progress/ver9, không cài đè hoặc nâng cấp môi trường chung để ép khớp kết quả.
2. **Cửa sổ:** kiểm tra ngày gốc hợp lệ 22/01/2022–06/10/2026; audit tương lai và trước cửa sổ; đối chiếu lag/rolling bằng ví dụ nhỏ tính độc lập, gồm đầu/cuối tháng/năm.
3. **Split:** kiểm tra số ngày, ba ngày gốc gap, ngày cuối nhãn, tuning không trùng calibration mùa đầu; fit scaler/Nyström/model chỉ nhận train. Kiểm tra metadata snapshot và nhãn sẵn có khi refit.
4. **Khoảng:** kiểm tra thứ hạng 1-based và biên bằng ví dụ nhỏ đã biết kết quả; ba mức lồng nhau, hữu hạn, đúng sàn; thiếu nhãn tương lai vẫn xuất đủ 144 mốc.
5. **Metrics và lựa chọn:** kiểm tra không vượt biên, vượt dưới/trên, spike đơn lẻ, ties CVaR, run qua hai ngày trong cùng cửa sổ, chuỗi hằng và tập con rỗng. Đối chiếu M_D với max đúng 144 hàng/ngày gốc; kiểm tra đẳng thức pinball–IS và trường hợp khoảng cực rộng không tự thắng nhờ severe miss rate bằng 0. Kiểm tra loss ngày gốc/HAC, nhánh V không dương, cache/resume và ngân sách retry SVR đúng quy tắc đã chốt.
6. **Độ đầy đủ:** 365×144=52,560 hàng mỗi cặp hoặc baseline; đủ ba khoảng, không trùng khóa. Baseline không nhân năm theo scaler. Kiểm tra mẫu số và tổng hợp mùa/chân trời.
7. **Thực thi:** khi smoke check đạt mới chạy notebook hoàn chỉnh trong môi trường phù hợp; lưu output thực, kiểm tra bảng/hình rồi viết nhận xét. Không coi kiểm tra dự kiến là đã chạy hoặc đưa số huấn luyện giả định vào báo cáo.

## 11. Thứ tự thực hiện và giới hạn lần cập nhật này

Khi được yêu cầu triển khai: đối chiếu progress → đặc trưng/audit → split/metrics/conformal → tuning/đóng băng → backtest bốn mùa → phân tích an toàn → lưu pipeline/suy luận và hoàn thiện báo cáo.

**Lần cập nhật hiện tại chỉ sửa file kế hoạch.** Chưa tạo notebook final, chưa train, chưa chạy benchmark và chưa công bố cấu hình đạt an toàn. Những chi tiết chưa có (công suất, lịch cam kết, cơ chế phạt, chi phí pin) được ghi là giới hạn; không chặn phần đánh giá dự báo đã xác định hoặc tự suy ra số tiền phạt.
