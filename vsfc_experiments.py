# -*- coding: utf-8 -*-
"""Chay: python vsfc_experiments.py synthetic_train.csv synthetic_val.csv topic
Ket qua: results_<target>.json, fig_<target>_*.png, bang_<target>_*.tex, models_<target>.joblib
"""
import sys, re, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import FunctionTransformer
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, f1_score,
                             confusion_matrix, classification_report)
from vsfc_preprocess import PREP, strip_diacritics, lower_clean, is_english
from vsfc_resources import LABEL_DESC

TRAIN_PATH = sys.argv[1] if len(sys.argv) > 1 else "synthetic_train.csv"
VAL_PATH = sys.argv[2] if len(sys.argv) > 2 else "synthetic_val.csv"
TARGET = sys.argv[3] if len(sys.argv) > 3 else "topic"
SEED = 42
np.random.seed(SEED)
R = {"target": TARGET}
T0 = time.time()


def log(msg):
    print("[%4.0fs] %s" % (time.time() - T0, msg), flush=True)


def f1s(x):  # dinh dang phan tram, dau phay
    return ("%.1f" % (x * 100)).replace(".", ",")


def write_tex(name, text):
    with open("bang_%s_%s.tex" % (TARGET, name), "w", encoding="utf-8") as f:
        f.write(text)


# ---------- Buoc 1: doc du lieu ----------
def load(path):
    xlsx = path.lower().endswith((".xlsx", ".xls"))
    rd = pd.read_excel if xlsx else pd.read_csv
    raw = rd(path, header=None)
    data = None
    for r in range(min(5, len(raw))):          # tim dong tieu de that su (co chu "sentence")
        row = raw.iloc[r].astype(str).str.strip().str.lower().tolist()
        if "sentence" in row:
            data = raw.iloc[r + 1:].copy(); data.columns = row
            break
    if data is None:
        data = raw.iloc[:, :3].copy(); data.columns = ["sentence", "sentiment", "topic"]
    df = data[["sentence", "sentiment", "topic"]].dropna().copy()
    df["sentence"] = df["sentence"].astype(str).str.strip()
    for c in ["sentiment", "topic"]:
        df[c] = df[c].astype(str).str.strip().str.lower()
    return df.reset_index(drop=True)


train_raw, val_raw = load(TRAIN_PATH), load(VAL_PATH)
for d in (train_raw, val_raw):
    d["key"] = d["sentence"].apply(lower_clean)

R["n_train_raw"], R["n_val_raw"] = len(train_raw), len(val_raw)
# trung lap trong tung tap va giua hai tap
R["dup_train"] = int(train_raw.duplicated("key").sum())
R["dup_val"] = int(val_raw.duplicated("key").sum())
conf = train_raw.groupby("key")[TARGET].nunique()
R["conflict_train"] = int((conf > 1).sum())
train = train_raw.drop_duplicates("key").reset_index(drop=True)
val = val_raw.drop_duplicates("key").reset_index(drop=True)
val["in_train"] = val["key"].isin(set(train["key"]))
R["overlap_val_train"] = int(val["in_train"].sum())
R["n_train"], R["n_val"] = len(train), len(val)
for d in (train, val):
    d["is_en"] = d["sentence"].apply(is_english)
R["en_train"], R["en_val"] = int(train["is_en"].sum()), int(val["is_en"].sum())
R["len_mean"] = float(train["sentence"].str.split().str.len().mean())
R["len_min"] = int(train["sentence"].str.split().str.len().min())
R["len_max"] = int(train["sentence"].str.split().str.len().max())
labels = sorted(train[TARGET].unique())
R["labels"] = labels
R["train_counts"] = train[TARGET].value_counts().reindex(labels).to_dict()
R["val_counts"] = val[TARGET].value_counts().reindex(labels).fillna(0).astype(int).to_dict()
print(json.dumps({k: R[k] for k in R if k not in ("labels",)}, indent=1, ensure_ascii=False))

log("Da doc xong du lieu. Dang tien xu ly (tach tu) ...")
# ---------- Buoc 2: tien xu ly ----------
for k, f in PREP.items():
    train["x_" + k] = train["sentence"].apply(f)
    val["x_" + k] = val["sentence"].apply(f)
val_ascii_src = val["sentence"].apply(strip_diacritics)

log("Tien xu ly xong. Bat dau TN1 ...")
y_tr, y_va = train[TARGET], val[TARGET]
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    return dict(acc=accuracy_score(y_true, y_pred), p_macro=p, r_macro=r, f1_macro=f, f1_weighted=fw)


# ---------- TN1: chon cach tien xu ly bang kiem dinh cheo ----------
tn1 = {}
for key in ["raw", "tok", "tok_stop", "ascii"]:
    pipe = Pipeline([("vec", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)), ("clf", LinearSVC())])
    cv = cross_val_score(pipe, train["x_" + key], y_tr, cv=skf, scoring="f1_macro")
    pipe.fit(train["x_" + key], y_tr)
    m = metrics(y_va, pipe.predict(val["x_" + key]))
    m.update(cv_f1=float(cv.mean()), cv_std=float(cv.std()))
    tn1[key] = m
PRE = max(tn1, key=lambda k: tn1[k]["cv_f1"])
R["tn1"], R["pre_selected"] = tn1, PRE
log("TN1 xong, chon tien xu ly: %s. Bat dau TN2 (lau nhat, vai phut) ..." % PRE)
train["x_main"], val["x_main"] = train["x_" + PRE], val["x_" + PRE]
print("TN1 chon:", PRE, {k: round(v["cv_f1"], 4) for k, v in tn1.items()})

# ---------- TN2: 3 mo hinh x 2 bieu dien, tinh chinh bang GridSearchCV ----------
def make_vec(kind):
    return TfidfVectorizer(sublinear_tf=True) if kind == "tfidf" else CountVectorizer()

CLFS = {
    "NB":  (MultinomialNB(),                   {"clf__alpha": [0.1, 0.5, 1.0]}),
    "LR":  (LogisticRegression(max_iter=3000), {"clf__C": [1, 10, 100]}),
    "SVM": (LinearSVC(),                       {"clf__C": [0.1, 0.3, 1, 3, 10]}),
}
tn2, best_models = {}, {}
for rep in ["bow", "tfidf"]:
    for name, (clf, grid) in CLFS.items():
        pipe = Pipeline([("vec", make_vec(rep)), ("clf", clone(clf))])
        g = dict(grid); g["vec__ngram_range"] = [(1, 1), (1, 2)]
        gs = GridSearchCV(pipe, g, cv=skf, scoring="f1_macro", n_jobs=-1)
        t0 = time.time(); gs.fit(train["x_main"], y_tr); t_fit = time.time() - t0
        m = metrics(y_va, gs.predict(val["x_main"]))
        un = ~val["in_train"].values
        m["f1_unseen"] = float(f1_score(y_va[un], gs.predict(val["x_main"][un]), average="macro")) if un.sum() > 0 else float("nan")
        m.update(cv_f1=float(gs.best_score_), tune_time=t_fit, best={k: str(v) for k, v in gs.best_params_.items()})
        tn2["%s_%s" % (name, rep)] = m
        best_models["%s_%s" % (name, rep)] = gs.best_estimator_
        log("TN2 xong %s + %s (%.0fs)" % (name, rep, t_fit))
R["tn2"] = tn2
main_name = max(["NB", "LR", "SVM"], key=lambda n: tn2[n + "_tfidf"]["cv_f1"])
R["main_model_by_cv"] = main_name
nb, lr, svm = best_models["NB_tfidf"], best_models["LR_tfidf"], best_models["SVM_tfidf"]
svm_C = svm.named_steps["clf"].C
print("TN2 chon theo CV:", main_name, {k: round(v["f1_macro"], 4) for k, v in tn2.items()})

log("TN2 xong. Bat dau TN3 ...")
# ---------- TN3: n-gram tu va n-gram ky tu ----------
def sel(col):
    return FunctionTransformer(lambda d: d[col], validate=False)

def word_part(ng): return ("w", Pipeline([("s", sel("x_main")), ("v", TfidfVectorizer(ngram_range=ng, sublinear_tf=True))]))
def char_part(): return ("c", Pipeline([("s", sel("x_raw")), ("v", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True))]))

cfgs = {"word_1": [word_part((1, 1))], "word_12": [word_part((1, 2))], "char_25": [char_part()],
        "word_char": [word_part((1, 2)), char_part()]}
tn3 = {}
for k, parts in cfgs.items():
    pipe = Pipeline([("f", FeatureUnion(parts)), ("clf", LinearSVC(C=svm_C))])
    pipe.fit(train, y_tr)
    tn3[k] = metrics(y_va, pipe.predict(val))
    tn3[k]["n_features"] = int(pipe.named_steps["f"].transform(val.head(2)).shape[1])
R["tn3"] = tn3

log("TN3 xong. Bat dau TN4 ...")
# ---------- TN4: bo het dau tren tap kiem tra ----------
tn4 = {}
for k in ["raw", "tok", "ascii"]:
    pipe = Pipeline([("vec", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)), ("clf", LinearSVC(C=svm_C))])
    pipe.fit(train["x_" + k], y_tr)
    tn4["word_" + k] = {"original": metrics(y_va, pipe.predict(val["x_" + k])),
                        "no_diacritics": metrics(y_va, pipe.predict(val_ascii_src.apply(PREP[k])))}
pipe = Pipeline([("vec", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)), ("clf", LinearSVC(C=svm_C))])
pipe.fit(train["x_raw"], y_tr)
tn4["char_raw"] = {"original": metrics(y_va, pipe.predict(val["x_raw"])),
                   "no_diacritics": metrics(y_va, pipe.predict(val_ascii_src.apply(PREP["raw"])))}
R["tn4"] = tn4

log("TN4 xong. Bat dau TN5 ...")
# ---------- TN5: duong cong hoc ----------
fracs = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
lc = {n: [] for n in ["NB", "LR", "SVM"]}
for fr in fracs:
    sc = {n: [] for n in lc}
    for seed in range(3):
        sub = train.sample(frac=fr, random_state=seed) if fr < 1 else train
        for n, mdl in [("NB", nb), ("LR", lr), ("SVM", svm)]:
            m_ = clone(mdl).fit(sub["x_main"], sub[TARGET])
            sc[n].append(f1_score(y_va, m_.predict(val["x_main"]), average="macro"))
    for n in lc: lc[n].append(float(np.mean(sc[n])))
R["learning_curve"] = {"fracs": fracs, "n_rows": [int(len(train) * f) for f in fracs], **lc}

log("TN5 xong. Dang phan tich loi, luu mo hinh, ve hinh ...")
# ---------- Phan tich chi tiet mo hinh chinh ----------
best = best_models[main_name + "_tfidf"]
pred = best.predict(val["x_main"])
rep = classification_report(y_va, pred, output_dict=True, zero_division=0)
R["per_class"] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in rep.items() if k in labels}
cm = confusion_matrix(y_va, pred, labels=labels)
R["cm"] = cm.tolist()
pairs = [(a, b, int(cm[i, j])) for i, a in enumerate(labels) for j, b in enumerate(labels) if i != j and cm[i, j] > 0]
R["top_confusions"] = sorted(pairs, key=lambda t: -t[2])[:8]
wrong = val[pred != y_va].copy(); wrong["pred"] = pred[pred != y_va]
R["n_errors"] = int(len(wrong))
R["errors"] = wrong[["sentence", TARGET, "pred"]].rename(columns={TARGET: "true"}).head(30).to_dict("records")
R["n_err"] = {n: int((best_models[n + "_tfidf"].predict(val["x_main"]) != y_va).sum()) for n in ["NB", "LR", "SVM"]}

# cac tu dac trung cua Logistic Regression
vec = lr.named_steps["vec"]; clf = lr.named_steps["clf"]
fn = np.array(vec.get_feature_names_out())
top_terms = {}
for i, c in enumerate(clf.classes_):
    coefs = clf.coef_[i] if clf.coef_.shape[0] > 1 else (clf.coef_[0] if i == 1 else -clf.coef_[0])
    top_terms[c] = list(fn[np.argsort(coefs)[::-1][:8]])
R["top_terms_lr"] = top_terms

# nguong tin cay (Logistic Regression)
proba = lr.predict_proba(val["x_main"]); cf = proba.max(1); lp = lr.classes_[proba.argmax(1)]
R["threshold"] = [dict(thr=t, coverage=float((cf >= t).mean()),
                       acc_kept=float((lp[cf >= t] == y_va[cf >= t]).mean()) if (cf >= t).any() else 0.0)
                  for t in [0.0, 0.3, 0.4, 0.5, 0.6, 0.7]]
R["conf_correct"] = float(cf[lp == y_va].mean()); R["conf_wrong"] = float(cf[lp != y_va].mean()) if (lp != y_va).any() else float("nan")

# thoi gian du doan (pipeline TF-IDF + SVM, khong tinh tien xu ly)
t0 = time.time()
for _ in range(200): svm.predict([val["x_main"].iloc[0]])
R["latency_ms_svm"] = (time.time() - t0) / 200 * 1000

# ---------- Luu mo hinh ----------
svm_cal = CalibratedClassifierCV(svm, cv=skf, method="sigmoid").fit(train["x_main"], y_tr)
R["svm_cal_acc"] = float(accuracy_score(y_va, svm_cal.predict(val["x_main"])))
joblib.dump({"pre": PRE, "target": TARGET, "models": {"NB": nb, "LR": lr, "SVM": svm_cal}}, "models_%s.joblib" % TARGET)

# ---------- Hinh ve ----------
desc = LABEL_DESC.get(TARGET, {})
plt.rcParams.update({"font.size": 10})
fig, ax = plt.subplots(figsize=(6, 3.4))
tc = train[TARGET].value_counts().reindex(labels)
ax.bar(range(len(labels)), tc.values, color="#4472c4")
ax.set_xticks(range(len(labels))); ax.set_xticklabels([desc.get(l, l) for l in labels])
ax.set_ylabel("Số câu (tập huấn luyện)"); ax.set_ylim(0, tc.max() * 1.15)
for i, v in enumerate(tc.values): ax.text(i, v + tc.max() * 0.01, str(v), ha="center", fontsize=8)
fig.tight_layout(); fig.savefig("fig_%s_phan_bo_nhan.png" % TARGET, dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.2, 4.4))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(labels))); ax.set_xticklabels([desc.get(l, l) for l in labels], rotation=30, ha="right", fontsize=8)
ax.set_yticks(range(len(labels))); ax.set_yticklabels([desc.get(l, l) for l in labels], fontsize=8)
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9, color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xlabel("Nhãn dự đoán"); ax.set_ylabel("Nhãn thực tế"); fig.colorbar(im, shrink=0.8)
fig.tight_layout(); fig.savefig("fig_%s_confusion_matrix.png" % TARGET, dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 3.4)); names = ["NB", "LR", "SVM"]; w = 0.35; x = np.arange(3)
b1 = [tn2[n + "_bow"]["f1_macro"] * 100 for n in names]; b2 = [tn2[n + "_tfidf"]["f1_macro"] * 100 for n in names]
ax.bar(x - w / 2, b1, w, label="BoW", color="#a5a5a5"); ax.bar(x + w / 2, b2, w, label="TF-IDF", color="#4472c4")
for xi, v in zip(x - w / 2, b1): ax.text(xi, v + 0.2, "%.1f" % v, ha="center", fontsize=8)
for xi, v in zip(x + w / 2, b2): ax.text(xi, v + 0.2, "%.1f" % v, ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(["Naive Bayes", "Logistic Regression", "Linear SVM"])
ax.set_ylabel("Macro-F1 (%)"); ax.set_ylim(max(0, min(b1 + b2) - 8), min(101, max(b1 + b2) + 4)); ax.legend(loc="lower right")
fig.tight_layout(); fig.savefig("fig_%s_so_sanh_mo_hinh.png" % TARGET, dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 3.4))
for n, mk in zip(names, ["o", "s", "^"]): ax.plot(R["learning_curve"]["n_rows"], np.array(lc[n]) * 100, marker=mk, label=n)
ax.set_xlabel("Số câu dùng để huấn luyện"); ax.set_ylabel("Macro-F1 (%)"); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("fig_%s_learning_curve.png" % TARGET, dpi=200); plt.close(fig)

# ---------- Xuat bang LaTeX ----------
def esc(s): return str(s).replace("_", "\\_")
def tt(s): return "\\texttt{%s}" % esc(s)

write_tex("thongke", "\\begin{table}[H]\n\\centering\n\\caption{Thống kê hai tập dữ liệu sau khi làm sạch}\n\\label{tab:thongke}\n\\begin{tabular}{lcc}\n\\toprule\n & Tập huấn luyện & Tập kiểm tra \\\\\n\\midrule\n"
          "Số câu ban đầu & %d & %d \\\\\nCâu trùng lặp trong cùng tập (đã loại) & %d & %d \\\\\nSố câu sau khi làm sạch & %d & %d \\\\\n"
          "Câu tiếng Anh (ước lượng) & %d & %d \\\\\nCâu của tập kiểm tra đã có trong tập huấn luyện & -- & %d \\\\\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
          % (R["n_train_raw"], R["n_val_raw"], R["dup_train"], R["dup_val"], R["n_train"], R["n_val"], R["en_train"], R["en_val"], R["overlap_val_train"]))

rows = "".join("%s & %s & %d & %d \\\\\n" % (tt(l), desc.get(l, l), R["train_counts"][l], R["val_counts"][l]) for l in labels)
write_tex("nhan", "\\begin{table}[H]\n\\centering\n\\caption{Số câu theo nhãn ở hai tập dữ liệu}\n\\label{tab:nhan}\n\\begin{tabular}{llcc}\n\\toprule\nNhãn & Ý nghĩa & Huấn luyện & Kiểm tra \\\\\n\\midrule\n" + rows + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")

nm = {"raw": "Chữ thường, bỏ dấu câu (%s)" % tt("raw"), "tok": "Thêm tách từ PyVi (%s)" % tt("tok"),
      "tok_stop": "Tách từ và loại từ dừng (%s)" % tt("tok_stop"), "ascii": "Bỏ dấu tiếng Việt (%s)" % tt("ascii")}
rows = "".join("%s & %s & %s & %s & %s \\\\\n" % (nm[k], f1s(v["cv_f1"]), f1s(v["cv_std"]), f1s(v["acc"]), f1s(v["f1_macro"])) for k, v in tn1.items())
write_tex("tn1", "\\begin{table}[H]\n\\centering\\small\n\\caption{So sánh các cách tiền xử lý (Linear SVM, TF-IDF 1--2 gram, $C=1$)}\n\\label{tab:tn1}\n\\begin{tabular}{lcccc}\n\\toprule\nTiền xử lý & CV F1 (\\%) & Độ lệch chuẩn & Test Acc. (\\%) & Test F1 (\\%) \\\\\n\\midrule\n" + rows + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")

mn = {"NB": "Naive Bayes", "LR": "Logistic Regression", "SVM": "Linear SVM"}
rows = ""
for n in ["NB", "LR", "SVM"]:
    for rep_, rn in [("bow", "BoW"), ("tfidf", "TF-IDF")]:
        v = tn2["%s_%s" % (n, rep_)]
        rows += "%s & %s & %s & %s & %s & %s & %s \\\\\n" % (mn[n], rn, f1s(v["cv_f1"]), f1s(v["acc"]), f1s(v["p_macro"]), f1s(v["r_macro"]), f1s(v["f1_macro"]))
write_tex("tn2", "\\begin{table}[H]\n\\centering\\small\n\\caption{Kết quả các mô hình trên tập kiểm tra; các chỉ số tính theo \\%, P và R là Precision và Recall trung bình macro, F1 là Macro-F1}\n\\label{tab:tn2}\n\\begin{tabular}{llccccc}\n\\toprule\nMô hình & Biểu diễn & CV F1 & Acc. & P & R & F1 \\\\\n\\midrule\n" + rows + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")

n3 = {"word_1": "Từ, unigram", "word_12": "Từ, 1--2 gram", "char_25": "Ký tự 2--5 (văn bản gốc)", "word_char": "Từ 1--2 gram + ký tự 2--5"}
rows = "".join("%s & %d & %s & %s \\\\\n" % (n3[k], v["n_features"], f1s(v["acc"]), f1s(v["f1_macro"])) for k, v in tn3.items())
write_tex("tn3", "\\begin{table}[H]\n\\centering\n\\caption{Ảnh hưởng của loại đặc trưng (Linear SVM)}\n\\label{tab:tn3}\n\\begin{tabular}{lccc}\n\\toprule\nĐặc trưng & Số chiều & Accuracy (\\%) & Macro-F1 (\\%) \\\\\n\\midrule\n" + rows + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")

n4 = {"word_raw": "Từ 1--2 gram, giữ dấu (%s)" % tt("raw"), "word_tok": "Từ 1--2 gram, tách từ (%s)" % tt("tok"),
      "word_ascii": "Từ 1--2 gram, bỏ dấu (%s)" % tt("ascii"), "char_raw": "Ký tự 2--5, giữ dấu"}
rows = "".join("%s & %s & %s & %s \\\\\n" % (n4[k], f1s(v["original"]["f1_macro"]), f1s(v["no_diacritics"]["f1_macro"]),
               ("%+.1f" % ((v["no_diacritics"]["f1_macro"] - v["original"]["f1_macro"]) * 100)).replace(".", ",")) for k, v in tn4.items())
write_tex("tn4", "\\begin{table}[H]\n\\centering\n\\caption{Macro-F1 (\\%) trên tập kiểm tra gốc và trên tập đã bỏ hết dấu}\n\\label{tab:tn4}\n\\begin{tabular}{lccc}\n\\toprule\nCấu hình & Tập gốc & Bỏ hết dấu & Chênh lệch \\\\\n\\midrule\n" + rows + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")

rows = "".join("%s & %s & %s & %s & %d \\\\\n" % (desc.get(l, l), f1s(R["per_class"][l]["precision"]), f1s(R["per_class"][l]["recall"]), f1s(R["per_class"][l]["f1-score"]), int(R["per_class"][l]["support"])) for l in labels)
write_tex("pc", "\\begin{table}[H]\n\\centering\n\\caption{Precision, Recall, F1 theo nhãn (%s, TF-IDF)}\n\\label{tab:pc}\n\\begin{tabular}{lcccc}\n\\toprule\nNhãn & Precision (\\%%) & Recall (\\%%) & F1 (\\%%) & Số câu \\\\\n\\midrule\n" % mn[main_name] + rows + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")

rows = "".join("%s & %s & %s \\\\\n" % (str(e["sentence"]).replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#").replace("$", "\\$"), desc.get(e["true"], e["true"]), desc.get(e["pred"], e["pred"])) for e in R["errors"][:8])
write_tex("loi", "\\begin{table}[H]\n\\centering\\small\n\\caption{Một số câu dự đoán sai}\n\\label{tab:loi}\n\\begin{tabular}{p{7.5cm}p{3cm}p{3cm}}\n\\toprule\nCâu phản hồi & Nhãn thật & Dự đoán \\\\\n\\midrule\n" + rows + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")

rows = "".join("%s & %s & %s \\\\\n" % (("%.1f" % r_["thr"]).replace(".", ","), f1s(r_["coverage"]), f1s(r_["acc_kept"])) for r_ in R["threshold"])
write_tex("thr", "\\begin{table}[H]\n\\centering\n\\caption{Coverage và Accuracy theo ngưỡng tin cậy (Logistic Regression)}\n\\label{tab:thr}\n\\begin{tabular}{ccc}\n\\toprule\nNgưỡng $\\tau$ & Coverage (\\%) & Accuracy trên câu được trả lời (\\%) \\\\\n\\midrule\n" + rows + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")

json.dump(R, open("results_%s.json" % TARGET, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
log("XONG. Mo hinh chinh theo CV: %s | tien xu ly: %s. Chay o 4 de tai ketqua.zip" % (main_name, PRE))
