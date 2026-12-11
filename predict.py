"""Score a single cropped road sign."""

import argparse
import json

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from data import prepare
from model import SignNet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--weights", default="run/model.pt")
    args = parser.parse_args()
    model = SignNet()
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.eval()
    with Image.open(args.image) as image, torch.inference_mode():
        classes, logits = model(to_tensor(prepare(image)).unsqueeze(0))
        score = logits.sigmoid().item()
    print(json.dumps({"sign_class_id": classes.argmax(1).item(),
                      "occlusion_score": score, "occluded": score >= 0.5}, indent=2))


if __name__ == "__main__":
    main()
