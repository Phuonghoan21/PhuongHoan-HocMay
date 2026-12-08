import numpy as np
import joblib
import gradio as gr
from vsfc_preprocess import PREP
from vsfc_resources import LABEL_DESC, UI

saved = joblib.load("models_topic.joblib")
MODELS, PRE, TARGET = saved["models"], saved["pre"], saved["target"]
DESC = LABEL_DESC[TARGET]
NAMES = {"Naive Bayes": "NB", "Logistic Regression": "LR", "Linear SVM": "SVM"}
THRESHOLD = 0.5


def predict_label(text, model_name):
    model = MODELS[NAMES[model_name]]
    p = model.predict_proba([PREP[PRE](text)])[0]
    order = np.argsort(p)[::-1]
    top = [(model.classes_[i], p[i]) for i in order]
    if top[0][1] < THRESHOLD:
        label = UI["unknown"]
    else:
        label = DESC.get(top[0][0], top[0][0]) + " (" + top[0][0] + ")"
    conf = "%.1f%%" % (top[0][1] * 100)
    rank = "\n".join("%s: %.1f%%" % (DESC.get(c, c), v * 100) for c, v in top)
    return label, conf, rank


demo = gr.Interface(
    fn=predict_label,
    inputs=[gr.Textbox(label=UI["box"], lines=3),
            gr.Dropdown(list(NAMES), value="Logistic Regression", label=UI["model"])],
    outputs=[gr.Textbox(label=UI["label"]), gr.Textbox(label=UI["conf"]),
             gr.Textbox(label=UI["top"], lines=4)],
    title=UI["title"], examples=[[e, "Logistic Regression"] for e in UI["examples"]],
)

if __name__ == "__main__":
    demo.launch(share=True)
