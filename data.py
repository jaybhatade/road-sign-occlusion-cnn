"""Generate overlays on sign crops. Test pairs share the same source image."""

import random

from PIL import Image, ImageDraw
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor


def overlay(image, rng):
    layer = Image.new("RGBA", image.size)
    draw = ImageDraw.Draw(layer)
    x, y = (rng.randint(10, 24) for _ in range(2))
    kind = rng.choice(("leaves", "mud", "graffiti"))
    if kind == "graffiti":
        points = [(x + rng.randint(-10, 10), y + rng.randint(-10, 10)) for _ in range(6)]
        draw.line(points, fill=(39, 32, rng.randint(42, 140), 225), width=rng.randint(3, 5))
    else:
        for _ in range(rng.randint(5, 11)):
            left, top = x + rng.randint(-8, 5), y + rng.randint(-8, 5)
            shade = rng.randint(40, 95)
            if kind == "leaves":
                draw.polygon([(left, top + 3), (left + 4, top), (left + 10, top + 1),
                              (left + 5, top + 6)], fill=(shade, shade + 26, 23, 245))
            else:
                size = rng.randint(3, 10)
                draw.ellipse((left, top, left + size, top + size),
                             fill=(shade, int(shade * 0.7), 32, 230))
    return Image.alpha_composite(image.convert("RGBA"), layer).convert("RGB")


def prepare(image):
    return image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)


class SignViews(Dataset):
    def __init__(self, source, seed, paired=False):
        self.source = source
        self.seed = seed
        self.paired = paired

    def __len__(self):
        return len(self.source) * (2 if self.paired else 1)

    def __getitem__(self, index):
        if self.paired:
            source_index, hidden = divmod(index, 2)
            rng = random.Random(self.seed + source_index)
        else:
            source_index, rng = index, random
            hidden = rng.randrange(2)
        image, label = self.source[source_index]
        image = prepare(image)
        if hidden:
            image = overlay(image, rng)
        return to_tensor(image), label, float(hidden)
