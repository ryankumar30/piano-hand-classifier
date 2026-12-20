"""Gradio demo for the piano hand position classifier."""
from fastai.vision.all import *
import gradio as gr

learn = load_learner("model.pkl")
labels = learn.dls.vocab  # e.g. ['bad', 'good']


def predict(img):
    _, _, probs = learn.predict(img)
    return {str(labels[i]): float(probs[i]) for i in range(len(labels))}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Photo of your hand on the keys"),
    outputs=gr.Label(num_top_classes=2, label="Prediction"),
    title="Piano Hand Position Classifier",
    description="Upload a side-view photo. 'good' = curved fingers, 'bad' = flat fingers. "
                "Trained on photos of one person's hand on one piano, so it may not generalize.",
)

if __name__ == "__main__":
    demo.launch()
