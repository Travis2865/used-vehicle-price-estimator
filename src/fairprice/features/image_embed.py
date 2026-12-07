"""Photo features: CLIP image embeddings + zero-shot condition/modification scores.

CLIP (Radford et al., 2021) maps an image and a sentence into the same space, so
cosine similarity between a photo and "a photo of a car with a dented, damaged
body panel" vs. "a photo of a car with clean, undamaged body panels" gives a
damage probability without any labelled damage data (zero-shot).

If torch/transformers are unavailable (e.g. the smoke test), a tiny colour-
histogram extractor is used so the code path still runs. It is never the
encoder for real results, and results.json records which encoder was used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import LOG, P, load_df, save_df, torch_device

ZS_PROMPTS: dict[str, tuple[list[str], list[str]]] = {
    "damage": (["a photo of a car with a dented, damaged body panel",
                "a photo of a wrecked car with collision damage",
                "a photo of a car with a smashed bumper"],
               ["a photo of a car with clean, undamaged body panels",
                "a photo of a car in excellent cosmetic condition"]),
    "rust": (["a photo of a rusty car with corroded paint"],
             ["a photo of a car with shiny, rust-free paint"]),
    "lifted": (["a photo of a lifted truck with oversized off-road tires",
                "a photo of a lifted SUV with a suspension lift kit"],
               ["a photo of a vehicle at stock factory ride height"]),
    "custom_wheels": (["a photo of a car with custom aftermarket wheels",
                       "a photo of a car with large chrome aftermarket rims"],
                      ["a photo of a car with standard factory wheels"]),
    "dirty": (["a photo of a very dirty, muddy car"], ["a photo of a clean, freshly washed car"]),
    "pro_photo": (["a professional dealership photo of a car on a clean lot"],
                  ["an amateur blurry phone photo of a car"]),
    "interior": (["a photo of a car interior with seats and dashboard"], ["a photo of the outside of a car"]),
    "not_a_car": (["a placeholder image with text and no car", "a logo graphic with no vehicle"],
                  ["a photo of a car"]),
}
ZS_COLS = [f"img_zs_{k}" for k in ZS_PROMPTS]
ZS_LABELS = {"img_zs_damage": "visible body damage", "img_zs_rust": "rust", "img_zs_lifted": "lifted / off-road stance",
             "img_zs_custom_wheels": "aftermarket wheels", "img_zs_dirty": "dirty / muddy",
             "img_zs_pro_photo": "professional photo", "img_zs_interior": "interior shot",
             "img_zs_not_a_car": "no car in photo"}
MAX_AGG = {"img_zs_damage", "img_zs_rust", "img_zs_lifted", "img_zs_custom_wheels", "img_zs_dirty"}


def _to_tensor(out, kind: str, model):
    import torch
    if torch.is_tensor(out):
        return out
    for attr in (f"{kind}_embeds", "pooler_output"):
        v = getattr(out, attr, None)
        if v is not None:
            proj = getattr(model, "visual_projection" if kind == "image" else "text_projection", None)
            pdim = getattr(getattr(model, "config", None), "projection_dim", None)
            if proj is not None and pdim and v.shape[-1] != pdim:
                v = proj(v)
            return v
    if isinstance(out, (tuple, list)):
        return out[0]
    raise TypeError(f"Unexpected output type from get_{kind}_features: {type(out)}")


class ImageEncoder:
    def __init__(self, name: str, device: str | None = None):
        self.name = name
        self.device = device or torch_device()
        if name == "color-hist-fallback":
            self.kind = "fallback"
            return
        import torch
        from transformers import AutoModel, AutoProcessor
        self.kind = "clip"
        self.processor = AutoProcessor.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(self.device).eval()
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self._zs = None

    # ------------------------------------------------------------ embeddings
    def embed_pil(self, images: list) -> np.ndarray:
        if self.kind == "fallback":
            return np.stack([_hist_features(im) for im in images]).astype("float32")
        import torch
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=self.dtype, enabled=self.device == "cuda"):
            inputs = self.processor(images=[im.convert("RGB") for im in images], return_tensors="pt").to(self.device)
            z = _to_tensor(self.model.get_image_features(pixel_values=inputs["pixel_values"]), "image", self.model)
            z = torch.nn.functional.normalize(z.float(), dim=-1)
        return z.cpu().numpy().astype("float32")

    def embed_text(self, prompts: list[str]) -> np.ndarray:
        import torch
        with torch.inference_mode():
            inputs = self.processor(text=prompts, return_tensors="pt", padding=True).to(self.device)
            z = _to_tensor(self.model.get_text_features(**{k: v for k, v in inputs.items()
                                                           if k in ("input_ids", "attention_mask")}), "text", self.model)
            z = torch.nn.functional.normalize(z.float(), dim=-1)
        return z.cpu().numpy().astype("float32")

    # ------------------------------------------------------------ zero-shot
    def _prompt_bank(self):
        if self._zs is None:
            bank = {}
            for k, (pos, neg) in ZS_PROMPTS.items():
                tp, tn = self.embed_text(pos).mean(0), self.embed_text(neg).mean(0)
                bank[k] = (tp / np.linalg.norm(tp), tn / np.linalg.norm(tn))
            self._zs = bank
        return self._zs

    def zero_shot(self, emb: np.ndarray) -> pd.DataFrame:
        if self.kind == "fallback":
            return pd.DataFrame(np.nan, index=range(len(emb)), columns=ZS_COLS, dtype="float32")
        out = {}
        for k, (tp, tn) in self._prompt_bank().items():
            logits = 100.0 * np.stack([emb @ tp, emb @ tn], axis=1)
            logits -= logits.max(1, keepdims=True)
            p = np.exp(logits)
            out[f"img_zs_{k}"] = (p[:, 0] / p.sum(1)).astype("float32")
        return pd.DataFrame(out)


def _hist_features(im) -> np.ndarray:
    """Fallback (smoke test only): HSV histogram + brightness/darkness stats."""
    im = im.convert("RGB").resize((96, 72))
    a = np.asarray(im.convert("HSV"), dtype=np.float32) / 255.0
    h, s, v = a[..., 0], a[..., 1], a[..., 2]
    hist, _ = np.histogramdd(np.stack([h.ravel(), s.ravel(), v.ravel()], 1), bins=(8, 3, 3), range=((0, 1),) * 3)
    hist = hist.ravel() / hist.sum()
    g = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    edges = np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean()
    extra = np.array([g.mean(), g.std(), (g < 0.3).mean(), edges, s.mean()], dtype=np.float32)
    z = np.concatenate([hist, extra]).astype("float32")
    return z / (np.linalg.norm(z) + 1e-8)


def load_image_encoder(cfg: dict) -> ImageEncoder:
    for name in dict.fromkeys([cfg["image"]["encoder"], "openai/clip-vit-base-patch32"]):
        try:
            enc = ImageEncoder(name)
            LOG.info("Image encoder: %s on %s", name, enc.device)
            return enc
        except Exception as e:  # noqa: BLE001
            LOG.warning("Image encoder %s unavailable (%s: %s).", name, type(e).__name__, e)
    LOG.warning("!!! Using colour-histogram FALLBACK image features (smoke-test quality only) !!!")
    return ImageEncoder("color-hist-fallback")


def compute_image_features(cfg: dict) -> dict:
    """Embeds every usable photo; writes image_features.(parquet|pkl) + image_emb.npy."""
    from PIL import Image
    man = load_df(P(cfg, "processed_dir", "image_manifest"))
    use = man[man["usable"]].reset_index(drop=True)
    if len(use) == 0:
        LOG.warning("No usable photos -> skipping image embeddings.")
        return {"encoder": None, "n": 0}
    enc = load_image_encoder(cfg)
    bs = cfg["image"]["batch_size"]
    embs, keep = [], []
    img_dir = P(cfg, "image_dir")
    for i in range(0, len(use), bs):
        ids = use["listing_id"].iloc[i:i + bs].astype(str).tolist()
        ims, ok_ids = [], []
        for lid in ids:
            try:
                with Image.open(img_dir / f"{lid}.jpg") as im:
                    ims.append(im.convert("RGB"))
                    ok_ids.append(lid)
            except Exception:  # noqa: BLE001
                pass
        if ims:
            embs.append(enc.embed_pil(ims))
            keep += ok_ids
        if (i // bs) % 50 == 0:
            LOG.info("  embedded %d/%d photos", min(i + bs, len(use)), len(use))
    E = np.concatenate(embs, 0)
    zs = enc.zero_shot(E)
    feats = pd.concat([pd.DataFrame({"listing_id": keep}), zs], axis=1)
    np.save(P(cfg, "processed_dir", "image_emb.npy"), E)
    save_df(feats, P(cfg, "processed_dir", "image_features"))
    return {"encoder": enc.name, "n": int(len(keep)), "dim": int(E.shape[1])}
