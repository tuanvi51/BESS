# Tổng hợp Tài liệu tham chiếu — Dự án JEPX & BESS (Nhóm 07 - HUST)

Tài liệu này tổng hợp ngắn gọn nội dung cốt lõi của **tất cả tài liệu tham khảo, bài báo PDF, nguồn dữ liệu và danh sách video** trong [`Note Nhập môn ML 20261.docx`](../Note%20Nhập%20môn%20ML%2020261.docx), [`Group07_Progress_Report.pdf`](../Group07_Progress_Report.pdf) và [`JEPX_ML_Forecasting_DayAhead_24h_V9_Comprehensive.ipynb`](../JEPX_ML_Forecasting_DayAhead_24h_V9_Comprehensive.ipynb) để bạn đọc nhanh và ôn bảo vệ.

---

## 1. Lộ trình đọc nhanh cho ngày mai (Lê Tuấn Vĩ — Thành viên A)

Nếu thời gian có hạn, bạn đọc & xem đúng theo thứ tự 3 bước dưới đây (tránh sa đà vào 50+ link):
1. **Hiểu luật thị trường JEPX & nguồn dữ liệu** (~10 phút): Đọc Mục 2.1 và Mục 3 bên dưới để nắm chắc lý do chốt lệnh `10:00 JST` ngày `D-1`, *Solar Duck Curve*, và vì sao phải bỏ `intradaySpotPrice.csv`.
2. **Đọc tóm tắt 6 bài báo nền tảng** (~20 phút): Đọc Mục 2.2 bên dưới trước; khi cần xem công thức chi tiết mới mở 5 file PDF ngay trong thư mục `references/` này (ưu tiên mở [`Angelopoulos_Bates_Conformal_Prediction_Intro.pdf`](Angelopoulos_Bates_Conformal_Prediction_Intro.pdf) và [`Diebold_Mariano_1995_Comparing_Predictive_Accuracy_NBER.pdf`](Diebold_Mariano_1995_Comparing_Predictive_Accuracy_NBER.pdf) vì nhẹ và dễ đọc hơn).
3. **Xem 8 video YouTube trọng tâm** (~30–40 phút): Chỉ xem các video được gắn nhãn **`[Ưu tiên xem]`** ở Mục 4 (các video còn lại là tài liệu mở rộng tham khảo thêm như *DeepAR, TFT, GARCH, MAPIE*).

---

## 2. Tóm tắt các Bài báo Học thuật (Kèm nơi áp dụng trong V9)

### 2.1. Bài báo về Thị trường Điện & Dự báo Giá Điện (Nền nghiệp vụ)

| Tài liệu | Nội dung cốt lõi | Áp dụng ở đâu trong dự án |
|---|---|---|
| **Hohki, K. (2005)** — *Outline of Japan Electric Power Exchange (JEPX)*, IEEJ Vol. 125 No. 10 ([Tóm tắt SciXplorer](https://scixplorer.org/abs/2005IJTPE.125..922H/abstract?fromADS=true&ads_compat=1)) | Giới thiệu lịch sử thành lập sàn JEPX (vận hành từ `01/04/2005` khi Nhật tự do hóa ngành điện), cấu trúc hai thị trường Spot (Day-Ahead) và Forward, cùng quy tắc vận hành cơ bản. | Bối cảnh thị trường điện Nhật Bản trong Báo cáo giữa kỳ & Cell 0–1 của V9. |
| **Weron, R. (2014)** — *Electricity price forecasting: A review of the state-of-the-art with a look into the future*, *IJF* 30(4), 1030–1081 (DOI: `10.1016/j.ijforecast.2014.08.008`) | Tổng quan kinh điển các phương pháp EPF (AR/ARMAX, GARCH, cây/mạng nơ-ron); phân tích đặc thù giá điện (đuôi dày, gai giá, đa mùa vụ ngày/tuần/năm); khuyến nghị chuẩn đối chiếu **Day-of-Week Naive** và bắt buộc dùng **Diebold–Mariano Test** thay vì so sánh sai số cảm tính. | **Baseline #4** (`Weron 2014 Day-of-Week Naive`: T3–T6 lấy hôm qua, T7–CN–T2 lấy tuần trước ở Cell 11 V9) và động lực dùng kiểm định DM ở Cell 29 V9. |

### 2.2. Năm bài báo PDF đã tải sẵn trong `references/` + Holm (1979)

| File PDF / Tài liệu | Tác giả & Năm | Nội dung cốt lõi cần nhớ | Nơi áp dụng trong V9 |
|---|---|---|---|
| [`Shafer_Vovk_2008_Conformal_Prediction.pdf`](Shafer_Vovk_2008_Conformal_Prediction.pdf) | Shafer & Vovk (2008), *JMLR* | Đặt nền tảng toán học cho **Conformal Prediction**: bọc ngoài mọi mô hình dự báo điểm để xuất khoảng tin cậy **không cần giả định phân phối (*Distribution-Free*)**, dựa trên **Nonconformity Score** và giả định tính hoán đổi (**Exchangeability**). | Nền lý thuyết cho dải an toàn `90%` (Cell 17, 21–22, 27 V9). |
| [`Angelopoulos_Bates_Conformal_Prediction_Intro.pdf`](Angelopoulos_Bates_Conformal_Prediction_Intro.pdf) | Angelopoulos & Bates (2021), *arXiv:2107.07511* | Phiên bản hướng dẫn thực hành hiện đại của Conformal Prediction: trình bày **Split Conformal Prediction** (dùng 1 tập Calibration/Validation tính phân vị $\frac{\lceil(n+1)(1-\alpha)\rceil}{n}$ cho mọi mẫu hữu hạn), kèm bàn luận về *Distribution Shift* và chuỗi thời gian. | Công thức hiệu chuẩn khoảng `q_low`, `q_high` trên tập `Validation` ở Cell 17 V9 (và lý giải vì sao Concept Drift làm `PICP` lệch nhẹ khỏi `90%`). |
| [`Ke_2017_LightGBM.pdf`](Ke_2017_LightGBM.pdf) | Ke et al. (2017), *NeurIPS* | Giới thiệu **LightGBM** giải quyết bài toán GBDT chậm trên dữ liệu lớn bằng **GOSS** (*Gradient-based One-Side Sampling*: giữ mẫu gradient lớn, lấy mẫu ngẫu nhiên gradient nhỏ có nhân hệ số bù) và **EFB** (*Exclusive Feature Bundling*), kết hợp *Histogram binning* & *Leaf-wise growth* (nhanh hơn >20x). | Mô hình **M5 (`LGBMRegressor`)** — mô hình dẫn đầu về MAE (`2.813` / `2.826`) và ổn định qua `6/6` mùa CV. |
| [`Diebold_Mariano_1995_Comparing_Predictive_Accuracy_NBER.pdf`](Diebold_Mariano_1995_Comparing_Predictive_Accuracy_NBER.pdf) | Diebold & Mariano (1995), *JBES* / NBER T0169 | Đề xuất kiểm định thống kê so sánh độ chính xác hai mô hình dựa trên chuỗi hiệu hàm mất mát $d_t = L(e_{1t}) - L(e_{2t})$ với giả thuyết $H_0: \mathbb{E}[d_t] = 0$. | Kiểm định từng cặp mô hình theo sai số gộp ngày ($N = 90$, `Student-t df=89`) ở Cell 29 V9 (kết luận `LGBM` vs `Ridge` chưa khác biệt có ý nghĩa 5%). |
| **Holm, S. (1979)** *(không có PDF mở miễn phí — bản tóm tắt chuẩn)* | Holm (1979), *Scand. J. Statist.* 6(2), 65–70 | Thủ tục hiệu chỉnh tuần tự (**Holm–Bonferroni**) kiểm soát sai lầm loại I (*Family-wise Error Rate*) khi thực hiện nhiều kiểm định giả thuyết cùng lúc: xếp $p$-value tăng dần và nhân với $(m - i)$. | Hiệu chỉnh cột `P_Holm` cho 8 cặp so sánh ở Cell 29 V9 (ít bảo thủ hơn Bonferroni thường). |
| [`Mincer_Zarnowitz_1969_Evaluation_Economic_Forecasts.pdf`](Mincer_Zarnowitz_1969_Evaluation_Economic_Forecasts.pdf) | Mincer & Zarnowitz (1969), *NBER Chapter c1214* | Đề xuất hồi quy tuyến tính giá thực tế theo giá dự báo ($y = \alpha + \beta \hat{y} + \varepsilon$) để đánh giá độ không thiên lệch ($\alpha = 0, \beta = 1$) và phân rã sai số bình phương trung bình. | Biểu đồ **`Fig 5A`** (Cell 25–26 V9): phương trình $y = 0.92\hat{y} + 1.66$ ($R^2 = 0.693$) phát hiện hiện tượng nén biên độ ở đỉnh cao. |

---

## 3. Nguồn dữ liệu JEPX, Tài liệu Scikit-Learn & Colab cũ (từ Note & Báo cáo)

### 3.1. Dữ liệu & Luật thị trường JEPX
- **Trang chủ & Dữ liệu JEPX Spot chính thức**: https://www.jepx.jp/ | https://www.jepx.jp/en/electricpower/market-data/spot/
  - *Điểm cốt lõi*: Đấu thầu Day-Ahead đóng cổng **10:00 JST ngày `D-1`** theo cơ chế đấu giá đơn giá ẩn (*blind single-price auction*) cho **48 chu kỳ 30 phút**, sau đó công bố *System Price* và *9 Area Prices*.
- **Japanese Electricity Market Data Hub**: https://japanesepower.org/
  - *Điểm cốt lõi*: Cổng trực quan hóa và tải CSV sạch dữ liệu giá Spot/Intraday, khối lượng và 9 vùng điện lực Nhật Bản (nguồn tải [`jepxSpot.csv`](../jepxSpot.csv)).
- **ICE JEPX Catalog**: https://developer.ice.com/fixed-income-data-services/catalog/japanese-electric-power-exchange-jepx
  - *Điểm cốt lõi*: Danh mục phân phối dữ liệu thương mại & API của ICE cho thị trường JEPX Spot và Intraday theo 9 khu vực truyền tải.

### 3.2. Tài liệu Scikit-Learn (`Preprocessing`)
- **`StandardScaler` *(Nhánh P1 của Lê Tuấn Vĩ)***: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html — chuẩn hóa $z = (x - \mu)/\sigma$, chỉ `fit` trên Train rồi `transform` sang Val/Test.
- **`MinMaxScaler`**: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html — nén $[min, max]$ Train về $[0, 1]$ (`clip=False` mặc định nên giá trị Test có thể vượt biên `[0, 1]`).

### 3.3. Các link Google Drive / Colab cũ của nhóm (Chỉ tham khảo, không chỉnh sửa)
- **Sheet đăng ký đề tài của thầy Hiếu**: https://docs.google.com/spreadsheets/d/1uVvohFgAeR6ZP3iJ5kXYIyp_Vf2-6kwS8369pGoxETc/edit?usp=sharing (`Sheet1` dòng 32–36 là Nhóm 07).
- **Colab bản vibe code ban đầu**: https://colab.research.google.com/drive/1o2jfHahqKhGtzkrfWbS0gA_5PlEUJoMs?usp=sharing *(trộn `intradaySpotPrice.csv` gây rò rỉ dữ liệu; chỉ tham khảo khung tham số BESS `P_max=1000kW`, `E_cap=2000kWh`, `eta=0.88`, `c_deg=3.5` ở Cell 26)*.
- **Colab bản ver 08**: https://colab.research.google.com/drive/1C6HppRLyRMh3oHfVeBvP4mO4MF5A6g_E?usp=sharing *(bản tiền thân của V9: 25 đặc trưng, nạp file CSV/NPZ trung gian, chưa có `run_causal_audit`, DM Test, 6-Fold CV và `D+1..D+7`)*.
- **Colab báo cáo tiến độ giữa kỳ**: https://colab.research.google.com/drive/1prGZBfiBtfvVB_1XIntNbCVTeCb5ORJF?usp=sharing *(khớp 100% với [`Group07_Progress_Report.ipynb`](../Group07_Progress_Report.ipynb))*.
- **Colab bản V9 gốc**: https://colab.research.google.com/drive/1m1uRj5e0Bok2pm5TyArWuO3AJF6Ipfsy?usp=sharing *(bản trên máy [`JEPX_ML_Forecasting_DayAhead_24h_V9_Comprehensive.ipynb`](../JEPX_ML_Forecasting_DayAhead_24h_V9_Comprehensive.ipynb) đã được đồng bộ số liệu và khóa mốc `2026-10-08` chuẩn hơn bản này)*.

---

## 4. Danh sách Video học thuật & ôn tập bảo vệ (từ Note Nhập môn ML)

> **Ghi chú**: Các video gắn nhãn **`[Ưu tiên xem]`** là 8 video ngắn bám sát nhất những gì thực sự chạy trong code V9 và phần bảo vệ của **Thành viên A (Lê Tuấn Vĩ)**.

### Phần 1 — Dự báo khoảng, Conformal Prediction, Multi-Horizon & Proper Scoring Rules
- **1.1 Nền tảng Lý thuyết về Dự báo Khoảng & Bất định**:
  - Prediction Intervals vs. Confidence Intervals — Stats with Brian: http://www.youtube.com/watch?v=nA0BnTm_bU0
  - Kickstart Your Probabilistic Forecasting | PyData Amsterdam 2025 — Inge van den Ende: http://www.youtube.com/watch?v=RIIfZ_Akeoc
- **1.2 Conformal Prediction**:
  - **`[Ưu tiên xem]`** A Tutorial on Conformal Prediction — Anastasios Nikolas Angelopoulos: http://www.youtube.com/watch?v=nql000Lu_iE
  - Christoph Lippert | Conformal Prediction in Time Series | CGSI 2025: http://www.youtube.com/watch?v=Y2xwdohfTFE
  - Leveraging conformal prediction for calibrated probabilistic time series forecasts — Inge van den Ende: http://www.youtube.com/watch?v=--WcrDRtrYk
  - Three Easy Steps to Understand Conformal Prediction (CP) — Dr. Data Science: http://www.youtube.com/watch?v=oqK6rM8fbkk
  - Prediction Intervals with Conformal Inference — Rajistics: http://www.youtube.com/watch?v=ZUK4zR0IeLU
  - Conformal Prediction without Big Words — Second Approximation: http://www.youtube.com/watch?v=mrok29unYpk
  - Conformalized Quantile Regression in Python (MAPIE) — Professor Py: http://www.youtube.com/watch?v=ok6KCiOPors
  - Conformal Prediction: Get Reliable Uncertainty with MAPIE — Professor Py: http://www.youtube.com/watch?v=3j8Z_6rR1gM
  - Boosting AI Reliability: Uncertainty Quantification with MAPIE — PyData: http://www.youtube.com/watch?v=ZkLIWS9dlZI
- **1.3 Hồi quy Phân vị (Quantile Regression)** *(kiến thức mở rộng)*:
  - Quantile Regression - EXPLAINED! — CodeEmporium: http://www.youtube.com/watch?v=JvIzB3hULCo
  - The intuition behind quantile regression — alexcoad1: http://www.youtube.com/watch?v=OQGIdfEHNnQ
  - Linear vs. Quantile Regression — Meerkat Statistics: http://www.youtube.com/watch?v=ZW-zmA9_Pz0
  - XGBoost Quantile Regression — AlgoStalk: http://www.youtube.com/watch?v=PJDV84RzdZw
- **1.4 Đa chân trời & Học sâu Chuỗi thời gian** *(kiến thức mở rộng)*:
  - Time Series Forecasting using DeepAR and GluonTS — AIEngineering: http://www.youtube.com/watch?v=xcbj0RE3kfI
  - Nixtla: Deep Learning for Time Series Forecasting — Databricks: http://www.youtube.com/watch?v=i7JNt5qN2Sg
  - Time Series Forecasting Made Easy Using Dart Library — Krish Naik: http://www.youtube.com/watch?v=sXNXI2mE8DU
  - Time Series Forecasting - Modern Methodologies (N-BEATS, TimesNet, ETS) — Byte Goose AI: http://www.youtube.com/watch?v=gCwv5YYeP2k
  - IJCAI 2021 Tutorial: Modern Aspects of Big Time Series Forecasting — Bernie Wang: http://www.youtube.com/watch?v=AB3I9pdT46c
  - ML time series forecasting methods — Conf42: http://www.youtube.com/watch?v=ng8i5KPf6d0
- **1.5 Proper Scoring Rules**:
  - FFDS 3.07 Evaluation of probabilistic forecasts — Christoph Bergmeir: http://www.youtube.com/watch?v=OZuWzKju1TA

### Phần 2 — Kiến thức cốt lõi trong Đồ án JEPX & BESS
- **2.1 Nghiệp vụ Thị trường Điện & BESS**:
  - **`[Ưu tiên xem]`** What Is The Duck Curve? – Solar Grid Challenges & BESS Solutions — eFinancial Models: http://www.youtube.com/watch?v=PsElV7aoimk
  - Battery Storage Market Trends — Modo Energy: http://www.youtube.com/watch?v=2slkUcFHDyA
  - Integration of renewable energy and BESS — EPR Magazine: http://www.youtube.com/watch?v=6lTWxS7pnnU
- **2.2 Kỷ luật Nhân quả, Purged CV & Concept Drift (KS Test)**:
  - **`[Ưu tiên xem]`** Purged Cross-Validation Explained — Sam Whitby Coding: http://www.youtube.com/watch?v=pnlXcFJChNs
  - Mastering Time Series Cross-Validation — SystemDR: http://www.youtube.com/watch?v=-Hg6pIboV2w
  - Validation Techniques in Time Series Analysis — BioTech Whisperer: http://www.youtube.com/watch?v=oBFS22ciSBc
  - Machine Learning Fundamentals: Cross Validation — StatQuest: http://www.youtube.com/watch?v=fSytzGwwBVw
  - **`[Ưu tiên xem]`** Detecting Data Drift w/ The Kolmogorov-Smirnov (KS) Test — iQuant: http://www.youtube.com/watch?v=8BAuZjrrUAI
  - Kolmogorov-Smirnov test — Matthew E. Clapham: http://www.youtube.com/watch?v=ZO2RmSkXK3c
- **2.3 EDA & ACF/PACF**:
  - **`[Ưu tiên xem]`** Time Series Talk: Autocorrelation and Partial Autocorrelation — ritvikmath: http://www.youtube.com/watch?v=DeORzP0go5I
  - Autocorrelation (ACF) | Partial Autocorrelation (PACF) — Tech Classes: http://www.youtube.com/watch?v=EU8yO5WIOrg
  - What is Autocorrelation (ACF)? — Egor Howell: http://www.youtube.com/watch?v=GcJ__g_cimA
- **2.4 Feature Engineering & Mã hóa tuần hoàn**:
  - Feature Engineering for Time Series Forecasting — Kishan Manani: http://www.youtube.com/watch?v=2vMNiSeNUjI
  - **`[Ưu tiên xem]`** Encoding Seasonality Using Fourier Terms — Mathew K Analytics: http://www.youtube.com/watch?v=wu1cJHPIl0Y
  - Time Series Magic! Unlock Patterns with Cyclic Encoding — Karnika Kapoor: http://www.youtube.com/watch?v=ceh36yGRQ2w
  - Categorical & Date-Time Feature Engineering — coinslive: http://www.youtube.com/watch?v=dI8W3g4d4g8
- **2.5 Scaling & Chẩn đoán thang đo**:
  - ML01.4 | Scaling, Skew & Outliers — Dr. Sandeep Grover: http://www.youtube.com/watch?v=5xGK37MCJfk
  - Types Of Feature Transformation in ML — Krish Naik: http://www.youtube.com/watch?v=3gfhbXt9TcQ
  - **`[Ưu tiên xem]`** What is Feature Scaling and When to use it — Learn Machine Learning: http://www.youtube.com/watch?v=MtTDwiNR0jY
- **2.6 Các họ Mô hình (Ridge, KNN, SVR, Random Forest, LightGBM)**:
  - **`[Ưu tiên xem]`** Regularization Part 1: Ridge (L2) Regression — StatQuest: http://www.youtube.com/watch?v=Q81RR3yKn30
  - StatQuest: K-nearest neighbors — StatQuest: http://www.youtube.com/watch?v=HVXime0nQeI
  - Support Vector Machines Part 1 — StatQuest: http://www.youtube.com/watch?v=efR1C6CvhmE
  - StatQuest: Random Forests Part 1 — StatQuest: http://www.youtube.com/watch?v=J4Wdy0Wc_xQ
  - Gradient Boost Part 1 — StatQuest: http://www.youtube.com/watch?v=3CC4N4z3GJc
  - LightGBM – Full Mathematical Explanation — Vivek Pol: http://www.youtube.com/watch?v=MfcDjN0DpNQ
  - LightGBM vs XGBoost — Unfold Data Science: http://www.youtube.com/watch?v=9uxWzeLglr0
  - LightGBM Explained — Antosh Dyade: http://www.youtube.com/watch?v=3Gq0997-Ifk
- **2.7 Thang đo & Kiểm định thống kê**:
  - Forecasting Metrics | How To Evaluate Your Time Series Forecast — Egor Howell: http://www.youtube.com/watch?v=jhh4tHYmVew
  - CMAF FFT: Forecast Accuracy — Lancaster CMAF: http://www.youtube.com/watch?v=pD_yEmEQCeo
