"""Demo page. Run from the project folder: python app/app.py"""
import sys
from pathlib import Path

import gradio as gr

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.photo_check import MESSAGE, PhotoCheck
from src.predict import load_final_model, predict_photo

MODEL, THRESHOLD = load_final_model()
CHECK = PhotoCheck()
NOTE = ("Student research project, not a medical device. Always ask a doctor about a skin change. "
        "Photos stay on this computer, and temporary copies are deleted after a few minutes.")


def show_result(photo):
    if photo is None:
        return MESSAGE, None, None
    answer = predict_photo(MODEL, THRESHOLD, CHECK, photo)
    if not answer["valid"]:
        return answer["message"] + ". This does not look like a dermoscopic photo of a skin spot.", None, None
    if answer["see_a_doctor"]:
        advice = "Flagged: the model gives enough weight to a cancer class that a doctor should look at this."
    else:
        advice = "Not flagged. The model can be wrong, so still see a doctor if you are worried."
    text = f"{answer['class']} ({answer['confidence']:.0%} sure)\n{advice}"
    return text, answer["probabilities"], answer["heatmap"]


page = gr.Interface(
    fn=show_result,
    inputs=gr.Image(type="pil", label="Dermoscopic photo"),
    outputs=[gr.Textbox(label="Result"), gr.Label(num_top_classes=4, label="Class scores"),
             gr.Image(label="Where the model looked")],
    title="Skin lesion classifier",
    description=NOTE,
    flagging_mode="never",
    delete_cache=(60, 300),  # every minute, delete uploads older than five minutes
)

if __name__ == "__main__":
    page.launch()
