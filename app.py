from pathlib import Path

import cv2
import gradio as gr
import torch

from resnet_model import build_resnet18

CHECKPOINT = Path(__file__).parent / "checkpoints" / "best_Resnet18.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    model = build_resnet18()
    model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


def preprocess(img):
    img = cv2.resize(img, (128, 128))
    x = torch.from_numpy(img)
    x = x.permute(2, 0, 1)
    x = x.float() / 255.0
    x = x.unsqueeze(0)
    return x


def predict(img):
    if img is None:
        return None

    x = preprocess(img).to(DEVICE)

    with torch.no_grad():
        outputs = model(x)
        probs = torch.softmax(outputs, dim=1)[0]

    return {"Cat": probs[0].item(), "Dog": probs[1].item()}


model = load_model()

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", label="Image"),
    outputs=gr.Label(label="Prediction"),
    title="Cat vs Dog Classifier",
    description=(
        "Fine-tuned ResNet18. The model only knows two classes, so an image that is "
        "neither a cat nor a dog still gets one of the two labels."
    ),
    flagging_mode="never",
    analytics_enabled=False,
)

if __name__ == "__main__":
    demo.launch(inbrowser=True)
