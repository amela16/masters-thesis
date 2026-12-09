from collections.abc import Callable

import torch
from PIL import Image

# Kept free of src imports so config and model modules can share it without cycles.
type Transform = Callable[[Image.Image], torch.Tensor]
