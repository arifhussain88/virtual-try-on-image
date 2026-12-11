"""Find the garment in a render with SAM 2.1, guided by fixed points on the mannequin."""
import cv2
import numpy as np
import torch
from PIL import Image

from .categories import CATEGORIES
from .colour import product_mask

MODEL_ID = "facebook/sam2.1-hiera-large"


class Segmenter:
    def __init__(self):
        from transformers import Sam2Model, Sam2Processor
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = Sam2Model.from_pretrained(MODEL_ID).eval().to(self.device)
        self.processor = Sam2Processor.from_pretrained(MODEL_ID)

    def _segment(self, image: Image.Image, points, labels):
        inputs = self.processor(images=image, input_points=[[points]], input_labels=[[labels]],
                                return_tensors="pt").to(self.device)
        sizes = inputs.pop("original_sizes")
        with torch.no_grad():
            inputs["image_embeddings"] = self.model.get_image_embeddings(inputs.pop("pixel_values"))
            out = self.model(**inputs, multimask_output=False)
            for _ in range(2):  # feed the mask back in to sharpen it
                out = self.model(**inputs, input_masks=out.pred_masks[:, 0], multimask_output=False)
        mask = self.processor.post_process_masks(out.pred_masks.cpu(), sizes.cpu())[0][0, 0].numpy()
        return mask.astype(bool), float(out.iou_scores.max())

    def garment_mask(self, render: Image.Image, key: str):
        """Find the garment in a render. Returns (boolean mask, confidence 0 to 1)."""
        cat = CATEGORIES[key]
        x0, y0, x1, y1 = cat.crop
        scale = render.width / (x1 - x0)
        marks = [(p, 1) for p in cat.on] + [(p, 0) for p in cat.off]
        marks = [((x, y), v) for (x, y), v in marks if x0 <= x < x1 and y0 <= y < y1]
        return self._segment(render, [[(x - x0) * scale, (y - y0) * scale] for (x, y), _ in marks],
                             [v for _, v in marks])

    def product_mask(self, photo: Image.Image):
        """Find the product in its studio photo, without its shadow."""
        rough = product_mask(np.asarray(photo)).astype(np.uint8)
        # Two layouts of points: one on the thickest parts, one spread over a grid so that
        # brims, cuffs and buckles are included. Each misses something the other finds.
        w, h = photo.size
        corners = [[x * w, y * h] for x, y in ((0.04, 0.04), (0.96, 0.04), (0.04, 0.96), (0.96, 0.96))]
        masks, scores = [], []
        for points in (_thickest(rough, photo.width), _grid(rough, photo.width)):
            mask, score = self._segment(photo, points + corners, [1] * len(points) + [0] * len(corners))
            masks.append(mask); scores.append(score)
        return masks[0] | masks[1], min(scores)


def _thickest(rough: np.ndarray, width: int):
    left, points = rough.copy(), []
    for _ in range(6):
        depth = cv2.distanceTransform(left, cv2.DIST_L2, 5)
        _, peak, _, (x, y) = cv2.minMaxLoc(depth)
        if peak < 6:
            break
        points.append([float(x), float(y)])
        cv2.circle(left, (x, y), max(int(peak * 1.5), width // 8), 0, cv2.FILLED)
    return points


def _grid(rough: np.ndarray, width: int):
    core = cv2.distanceTransform(rough, cv2.DIST_L2, 5)
    x, y, bw, bh = cv2.boundingRect(rough)
    points = []
    for row in range(5):
        for col in range(3):
            cx, cy = x + bw * col // 3, y + bh * row // 5
            _, depth, _, (px, py) = cv2.minMaxLoc(core[cy:cy + bh // 5, cx:cx + bw // 3])
            if depth > 0.02 * width:
                points.append([float(cx + px), float(cy + py)])
    return points
