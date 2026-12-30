import argparse
from pathlib import Path

import torch
from PIL import Image

from main import DEVICE, MODEL_PATH, ROOT, build_model, image_transform


def main():
    parser = argparse.ArgumentParser(description="Classify a cat or dog photo.")
    parser.add_argument("image", nargs="?", type=Path, default=ROOT / "cat_predict.jpg")
    default_model = MODEL_PATH if MODEL_PATH.exists() else ROOT / "cat_dog_model_1.pth"
    parser.add_argument("--model", type=Path, default=default_model)
    args = parser.parse_args()

    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    if "state_dict" in checkpoint:
        size = checkpoint["image_size"]
        classes = checkpoint["classes"]
        model = build_model(size, checkpoint["hidden_units"], checkpoint["dropout"])
        weights = checkpoint["state_dict"]
    else:
        # Older files contain only the weights. The first version omitted dropout.
        size = 128
        classes = ["Cat", "Dog"]
        weights = checkpoint
        model = build_model(size, weights["10.weight"].shape[0], 0.0)
        if "12.weight" in weights:
            del model[12]

    model.load_state_dict(weights)
    model.to(DEVICE).eval()
    with Image.open(args.image) as image:
        tensor = image_transform(size)(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        probabilities = model(tensor.to(DEVICE)).softmax(dim=1)[0]
    index = probabilities.argmax().item()
    print(f"{classes[index]} ({probabilities[index].item():.1%})")


if __name__ == "__main__":
    main()
