# Tieu-luan-hoc-may
# PHÂN LOẠI CHỦ ĐỀ PHẢN HỒI CỦA SINH VIÊN

## 1. Giới thiệu đề tài

Đề tài xây dựng hệ thống học máy nhằm phân loại chủ đề phản hồi của sinh viên thông qua dữ liệu văn bản tiếng Việt.

Hệ thống thực hiện tiền xử lý dữ liệu, trích xuất đặc trưng, huấn luyện và đánh giá các mô hình học máy. Ngoài ra, đề tài còn xây dựng giao diện demo cho phép người dùng nhập nội dung phản hồi và nhận kết quả dự đoán.

## 2. Công nghệ sử dụng

- Ngôn ngữ lập trình: Python.
- Môi trường thực nghiệm: Google Colab.
- Thư viện xử lý văn bản: PyVi.
- Thư viện học máy: Scikit-learn.
- Thư viện xử lý dữ liệu: NumPy, Pandas.
- Thư viện trực quan hóa: Matplotlib.
- Xây dựng giao diện demo: Gradio.
- Lưu trữ mô hình: Joblib.

## 3. Cấu trúc các tệp

| Tên tệp | Chức năng |
|---|---|
| `chay_tren_colab.ipynb` | Notebook thực hiện toàn bộ quá trình thực nghiệm trên Google Colab. |
| `vsfc_preprocess.py` | Tiền xử lý văn bản, tách từ và loại bỏ từ dừng. |
| `vsfc_experiments.py` | Huấn luyện, thực nghiệm và đánh giá các mô hình học máy. |
| `vsfc_demo.py` | Xây dựng giao diện demo dự đoán chủ đề phản hồi. |
| `vsfc_resources.py` | Lưu trữ tài nguyên dùng chung, nhãn phân loại và nội dung giao diện. |
| `synthetic_train.xlsx` | Dữ liệu huấn luyện. |
| `synthetic_val.xlsx` | Dữ liệu kiểm định. |

## 4. Các mô hình thực nghiệm

Đề tài tiến hành thực nghiệm và so sánh ba mô hình:

- Naive Bayes (NB).
- Logistic Regression (LR).
- Linear Support Vector Machine (SVM).

Các nội dung thực nghiệm bao gồm:

- So sánh các phương pháp tiền xử lý văn bản.
- So sánh hai phương pháp biểu diễn đặc trưng BoW và TF-IDF.
- Khảo sát đặc trưng n-gram từ và n-gram ký tự.
- Đánh giá ảnh hưởng của việc bỏ dấu tiếng Việt.
- Khảo sát đường cong học tập và phân tích lỗi dự đoán.

Các chỉ số đánh giá gồm Accuracy, Precision, Recall và Macro-F1.

## 5. Hướng dẫn chạy chương trình

### Bước 1: Mở Google Colab

Truy cập: https://colab.research.google.com/

Mở tệp `chay_tren_colab.ipynb`.

### Bước 2: Cài đặt thư viện

Chạy ô lệnh cài đặt thư viện trong notebook:

```python
!pip install -q pyvi gradio
```

### Bước 3: Tải dữ liệu và mã nguồn

Chạy ô tải tệp và chọn đầy đủ 6 tệp sau:

- `synthetic_train.xlsx`
- `synthetic_val.xlsx`
- `vsfc_preprocess.py`
- `vsfc_experiments.py`
- `vsfc_resources.py`
- `vsfc_demo.py`

### Bước 4: Thực hiện thực nghiệm

Chạy lệnh:

```python
!python vsfc_experiments.py synthetic_train.xlsx synthetic_val.xlsx topic
```

Chương trình sẽ tiến hành tiền xử lý, huấn luyện và đánh giá các mô hình.

### Bước 5: Lưu kết quả

Sau khi thực nghiệm hoàn tất, notebook sẽ đóng gói các kết quả thành tệp `ketqua.zip` để tải về.

### Bước 6: Chạy giao diện demo

Sau khi tạo được mô hình `models_topic.joblib`, chạy:

```python
!python vsfc_demo.py
```

Giao diện cho phép nhập nội dung phản hồi, lựa chọn mô hình và xem kết quả phân loại cùng độ tin cậy dự đoán.

## 6. Kết quả thực nghiệm

Các kết quả được chương trình tự động lưu dưới nhiều định dạng:

- Tệp JSON chứa kết quả và các chỉ số đánh giá.
- Hình ảnh biểu đồ phân tích.
- Bảng kết quả định dạng LaTeX.
- Tệp mô hình học máy đã huấn luyện.

## 7. Thông tin sinh viên

- **Sinh viên thực hiện:** Nguyễn Thị Phương Hoàn
- **Môn học:** Học máy
- **Nền tảng lưu trữ:** GitHub

---

Repository lưu trữ mã nguồn và dữ liệu phục vụ quá trình thực hiện tiểu luận.
