# Tài liệu tham chiếu Dự án JEPX & BESS — Nhóm 07 (HUST)

Thư mục này tập hợp các tài liệu gốc, phiên bản notebook tham chiếu và bài báo học thuật liên quan tới đề tài **"Dự báo thị trường điện JEPX và tối ưu hóa điều hành BESS bằng các phương pháp học máy"** (phục vụ rà soát và bảo vệ cuối kỳ).

## 1. File đã tải về tại thư mục `references/`

| File | Nguồn / Mô tả | Ghi chú |
|---|---|---|
| [`sheet_thay_Hieu.xlsx`](sheet_thay_Hieu.xlsx) | [Google Sheets của thầy Hiếu](https://docs.google.com/spreadsheets/d/1uVvohFgAeR6ZP3iJ5kXYIyp_Vf2-6kwS8369pGoxETc/edit?usp=sharing) | Danh sách đăng ký đề tài của lớp (`Group 7`, `Sheet1` dòng 32–36). |
| [`vibe_code.ipynb`](vibe_code.ipynb) | [Colab bản vibe code](https://colab.research.google.com/drive/1o2jfHahqKhGtzkrfWbS0gA_5PlEUJoMs?usp=sharing) | Bản thử nghiệm đầu (Intraday + Spot, 16 tổ hợp 4×4, K-Means, Apriori, BESS backtest). Chỉ dùng tham khảo, không dùng làm pipeline chính do rò rỉ Intraday. |
| [`ver08.ipynb`](ver08.ipynb) | [Colab bản ver 08](https://colab.research.google.com/drive/1C6HppRLyRMh3oHfVeBvP4mO4MF5A6g_E?usp=sharing) | Bản thu hẹp bài toán sang Day-Ahead 24h, ma trận 5×5, thêm `DecimalScaler` & Conformal 90% (25 đặc trưng, dùng CSV trung gian). |
| [`Shafer_Vovk_2008_Conformal_Prediction.pdf`](Shafer_Vovk_2008_Conformal_Prediction.pdf) | [JMLR Vol. 9 (2008)](https://jmlr.org/papers/volume9/shafer08a/shafer08a.pdf) | *A Tutorial on Conformal Prediction* — nền tảng lý thuyết khoảng tin cậy Conformal Prediction. |
| [`Angelopoulos_Bates_Conformal_Prediction_Intro.pdf`](Angelopoulos_Bates_Conformal_Prediction_Intro.pdf) | [arXiv:2107.07511](https://arxiv.org/abs/2107.07511) | *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*. |
| [`Ke_2017_LightGBM.pdf`](Ke_2017_LightGBM.pdf) | [NeurIPS 2017](https://proceedings.neurips.cc/paper_files/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf) | *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. |
| [`Diebold_Mariano_1995_Comparing_Predictive_Accuracy_NBER.pdf`](Diebold_Mariano_1995_Comparing_Predictive_Accuracy_NBER.pdf) | [NBER Working Paper T0169](https://www.nber.org/papers/t0169) | *Comparing Predictive Accuracy* — nền tảng kiểm định thống kê Diebold–Mariano. |
| [`Mincer_Zarnowitz_1969_Evaluation_Economic_Forecasts.pdf`](Mincer_Zarnowitz_1969_Evaluation_Economic_Forecasts.pdf) | [NBER Chapter c1214](https://www.nber.org/chapters/c1214) | *The Evaluation of Economic Forecasts* — hồi quy Mincer–Zarnowitz kiểm tra hiệu chuẩn dự báo. |

## 2. Nguồn dữ liệu & Tài liệu trực tuyến khác (từ Note & Báo cáo)

- **Dữ liệu JEPX Spot chính thức**: https://www.jepx.jp/en/electricpower/market-data/spot/ (trang chủ: https://www.jepx.jp/)
- **Japanese Electricity Market Data Hub**: https://japanesepower.org/
- **ICE JEPX Catalog**: https://developer.ice.com/fixed-income-data-services/catalog/japanese-electric-power-exchange-jepx
- **Bài báo IEEJ về thị trường JEPX (2005)**: https://scixplorer.org/abs/2005IJTPE.125..922H/abstract?fromADS=true&ads_compat=1
- **Scikit-learn Scalers**:
  - https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
  - https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html
- **Colab bản V9 gốc**: https://colab.research.google.com/drive/1m1uRj5e0Bok2pm5TyArWuO3AJF6Ipfsy?usp=sharing
- **Colab báo cáo tiến độ giữa kỳ**: https://colab.research.google.com/drive/1prGZBfiBtfvVB_1XIntNbCVTeCb5ORJF?usp=sharing
- **Bài báo kinh điển (bản truy cập NBER/DOI)**:
  - Weron, R. (2014). *Electricity price forecasting: A review of the state-of-the-art with a look into the future*. DOI: `10.1016/j.ijforecast.2014.08.008`
  - Diebold, F. X., & Mariano, R. S. (1995). *Comparing predictive accuracy*. NBER T0169: https://www.nber.org/papers/t0169
  - Holm, S. (1979). *A simple sequentially rejective multiple test procedure*. *Scandinavian Journal of Statistics*, 6(2), 65–70.
  - Mincer, J., & Zarnowitz, V. (1969). *The evaluation of economic forecasts*. NBER: https://www.nber.org/books-and-chapters/economic-forecasts-and-expectations-analysis-forecasting-behavior-and-performance/evaluation-economic-forecasts

## 3. Danh sách Video học thuật & ôn tập bảo vệ (từ Note Nhập môn ML)

### Phần 1 — Dự báo khoảng, Conformal Prediction, Multi-Horizon & Proper Scoring Rules
- **1.1 Nền tảng Lý thuyết về Dự báo Khoảng & Bất định**:
  - Prediction Intervals vs. Confidence Intervals — Stats with Brian: http://www.youtube.com/watch?v=nA0BnTm_bU0
  - Kickstart Your Probabilistic Forecasting | PyData Amsterdam 2025 — Inge van den Ende: http://www.youtube.com/watch?v=RIIfZ_Akeoc
- **1.2 Conformal Prediction**:
  - A Tutorial on Conformal Prediction — Anastasios Nikolas Angelopoulos: http://www.youtube.com/watch?v=nql000Lu_iE
  - Christoph Lippert | Conformal Prediction in Time Series | CGSI 2025: http://www.youtube.com/watch?v=Y2xwdohfTFE
  - Leveraging conformal prediction for calibrated probabilistic time series forecasts — Inge van den Ende: http://www.youtube.com/watch?v=--WcrDRtrYk
  - Three Easy Steps to Understand Conformal Prediction (CP) — Dr. Data Science: http://www.youtube.com/watch?v=oqK6rM8fbkk
  - Prediction Intervals with Conformal Inference — Rajistics: http://www.youtube.com/watch?v=ZUK4zR0IeLU
  - Conformal Prediction without Big Words — Second Approximation: http://www.youtube.com/watch?v=mrok29unYpk
  - Conformalized Quantile Regression in Python (MAPIE) — Professor Py: http://www.youtube.com/watch?v=ok6KCiOPors
  - Conformal Prediction: Get Reliable Uncertainty with MAPIE — Professor Py: http://www.youtube.com/watch?v=3j8Z_6rR1gM
  - Boosting AI Reliability: Uncertainty Quantification with MAPIE — PyData: http://www.youtube.com/watch?v=ZkLIWS9dlZI
- **1.3 Hồi quy Phân vị (Quantile Regression)**:
  - Quantile Regression - EXPLAINED! — CodeEmporium: http://www.youtube.com/watch?v=JvIzB3hULCo
  - The intuition behind quantile regression — alexcoad1: http://www.youtube.com/watch?v=OQGIdfEHNnQ
  - Linear vs. Quantile Regression — Meerkat Statistics: http://www.youtube.com/watch?v=ZW-zmA9_Pz0
  - XGBoost Quantile Regression — AlgoStalk: http://www.youtube.com/watch?v=PJDV84RzdZw
- **1.4 Đa chân trời & Học sâu Chuỗi thời gian**:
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
  - What Is The Duck Curve? – Solar Grid Challenges & BESS Solutions — eFinancial Models: http://www.youtube.com/watch?v=PsElV7aoimk
  - Battery Storage Market Trends — Modo Energy: http://www.youtube.com/watch?v=2slkUcFHDyA
  - Integration of renewable energy and BESS — EPR Magazine: http://www.youtube.com/watch?v=6lTWxS7pnnU
- **2.2 Kỷ luật Nhân quả, Purged CV & Concept Drift (KS Test)**:
  - Purged Cross-Validation Explained — Sam Whitby Coding: http://www.youtube.com/watch?v=pnlXcFJChNs
  - Mastering Time Series Cross-Validation — SystemDR: http://www.youtube.com/watch?v=-Hg6pIboV2w
  - Validation Techniques in Time Series Analysis — BioTech Whisperer: http://www.youtube.com/watch?v=oBFS22ciSBc
  - Machine Learning Fundamentals: Cross Validation — StatQuest: http://www.youtube.com/watch?v=fSytzGwwBVw
  - Detecting Data Drift w/ The Kolmogorov-Smirnov (KS) Test — iQuant: http://www.youtube.com/watch?v=8BAuZjrrUAI
  - Kolmogorov-Smirnov test — Matthew E. Clapham: http://www.youtube.com/watch?v=ZO2RmSkXK3c
- **2.3 EDA & ACF/PACF**:
  - Time Series Talk: Autocorrelation and Partial Autocorrelation — ritvikmath: http://www.youtube.com/watch?v=DeORzP0go5I
  - Autocorrelation (ACF) | Partial Autocorrelation (PACF) — Tech Classes: http://www.youtube.com/watch?v=EU8yO5WIOrg
  - What is Autocorrelation (ACF)? — Egor Howell: http://www.youtube.com/watch?v=GcJ__g_cimA
- **2.4 Feature Engineering & Mã hóa tuần hoàn**:
  - Feature Engineering for Time Series Forecasting — Kishan Manani: http://www.youtube.com/watch?v=2vMNiSeNUjI
  - Encoding Seasonality Using Fourier Terms — Mathew K Analytics: http://www.youtube.com/watch?v=wu1cJHPIl0Y
  - Time Series Magic! Unlock Patterns with Cyclic Encoding — Karnika Kapoor: http://www.youtube.com/watch?v=ceh36yGRQ2w
  - Categorical & Date-Time Feature Engineering — coinslive: http://www.youtube.com/watch?v=dI8W3g4d4g8
- **2.5 Scaling & Chẩn đoán thang đo**:
  - ML01.4 | Scaling, Skew & Outliers — Dr. Sandeep Grover: http://www.youtube.com/watch?v=5xGK37MCJfk
  - Types Of Feature Transformation in ML — Krish Naik: http://www.youtube.com/watch?v=3gfhbXt9TcQ
  - What is Feature Scaling and When to use it — Learn Machine Learning: http://www.youtube.com/watch?v=MtTDwiNR0jY
- **2.6 Các họ Mô hình (Ridge, KNN, SVR, Random Forest, LightGBM)**:
  - Regularization Part 1: Ridge (L2) Regression — StatQuest: http://www.youtube.com/watch?v=Q81RR3yKn30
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
