# -*- coding: utf-8 -*-
"""Tai nguyen dung chung cho bai toan phan loai phan hoi sinh vien."""

VI_CHARS = ("àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡ"
            "ùúụủũưừứựửữỳýỵỷỹđ")

EN_WORDS = {"the", "and", "is", "are", "of", "to", "in", "for", "with", "that", "their",
            "students", "student", "university", "teachers", "lecturers", "this", "it"}

STOPWORDS = {
    "và", "của", "là", "có", "các", "những", "một", "cho", "để", "với", "này", "trong",
    "khi", "rất", "đã", "sẽ", "cũng", "thì", "mà", "như", "nên", "từ", "đó", "đến", "tại",
    "về", "ở", "the", "and", "of", "to", "in", "is", "are", "a", "for",
}

LABEL_DESC = {
    "topic": {"lecturer": "Giảng viên", "curriculum": "Chương trình đào tạo",
              "facility": "Cơ sở vật chất", "others": "Khác"},
    "sentiment": {"positive": "Tích cực", "neutral": "Trung tính", "negative": "Tiêu cực"},
}

UI = {
    "title": "Phân loại chủ đề phản hồi của sinh viên",
    "box": "Nhập phản hồi của sinh viên",
    "model": "Chọn mô hình",
    "label": "Chủ đề dự đoán",
    "conf": "Độ tin cậy",
    "top": "Các chủ đề có xác suất cao nhất",
    "unknown": "Chưa xác định (độ tin cậy thấp)",
    "examples": ["Giảng viên giảng bài rất dễ hiểu và nhiệt tình.",
                 "Phòng học thiếu máy chiếu và điều hòa hay hỏng.",
                 "Chương trình học có nhiều môn không cần thiết."],
}
