"""DINOv2-small CLS embeddings (L2-normalised) — appearance, scene and cut similarity."""

import cv2
import numpy as np


def embedder():
    import torch
    from transformers import AutoImageProcessor, AutoModel

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    model = AutoModel.from_pretrained("facebook/dinov2-small").to(dev).eval()

    @torch.no_grad()
    def embed(imgs: list[np.ndarray]) -> np.ndarray:
        out = []
        for i in range(0, len(imgs), 32):
            batch = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in imgs[i : i + 32]]
            x = proc(images=batch, return_tensors="pt").to(dev)
            v = model(**x).last_hidden_state[:, 0]
            out.append(torch.nn.functional.normalize(v, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 384), np.float32)

    return embed
