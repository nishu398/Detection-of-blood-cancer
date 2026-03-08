import argparse, torch
from PIL import Image
from torchvision import transforms
from mymodel import build_model

def load_checkpoint(path):
    data = torch.load(path, map_location="cpu")
    return data["model_state"], data["classes"], data["img_size"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--image", type=str, required=True)
    args = ap.parse_args()

    state, classes, img_size = load_checkpoint(args.checkpoint)
    model = build_model(num_classes=len(classes), pretrained=False)
    model.load_state_dict(state, strict=True)
    model.eval()

    tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    img = Image.open(args.image).convert("RGB")
    x = tfms(img).unsqueeze(0)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        conf, pred_idx = probs.max(dim=0)
        label = classes[pred_idx.item()]
        print(f"Prediction: {label} (confidence {conf.item():.4f})")

if __name__ == "__main__":
    main()
