from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np
from ultralytics import SAM


class Segmenter:
    """Singleton-style SAM wrapper with lazy model loading."""

    def __init__(self, model_path: str = "sam_b.pt") -> None:
        self.model_path = model_path
        self._model: SAM | None = None
        self._lock = Lock()

    def load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is None:
                self._model = SAM(self.model_path)

    def _parse_prompt(
        self,
        prompt_text: str | None,
        x_coord: float | None,
        y_coord: float | None,
    ) -> tuple[list[list[float]], list[int]]:
        if x_coord is not None and y_coord is not None:
            return [[float(x_coord), float(y_coord)]], [1]

        if prompt_text:
            cleaned = prompt_text.strip()
            if "," in cleaned:
                parts = [p.strip() for p in cleaned.split(",")]
                if len(parts) >= 2:
                    try:
                        x_val = float(parts[0])
                        y_val = float(parts[1])
                        label = int(parts[2]) if len(parts) > 2 else 1
                        return [[x_val, y_val]], [label]
                    except ValueError as exc:
                        raise ValueError(
                            "prompt_text must be 'x,y' or 'x,y,label' when coordinates are not passed"
                        ) from exc

        raise ValueError(
            "A point prompt is required. Provide --x-coord/--y-coord or prompt_text in 'x,y' format."
        )

    def segment(
        self,
        image_path: str,
        output_dir: str,
        prompt_text: str | None = None,
        x_coord: float | None = None,
        y_coord: float | None = None,
    ) -> dict[str, Any]:
        self.load()
        assert self._model is not None

        image_path_obj = Path(image_path)
        if not image_path_obj.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        points, labels = self._parse_prompt(prompt_text, x_coord, y_coord)

        results = self._model.predict(
            source=str(image_path_obj),
            points=points,
            labels=labels,
            verbose=False,
            save=False,
        )

        if not results:
            raise RuntimeError("SAM produced no results")

        result = results[0]
        if result.masks is None or result.boxes is None or len(result.masks.data) == 0:
            raise RuntimeError("No mask found for the provided prompt")

        mask_tensor = result.masks.data[0]
        mask = (mask_tensor.cpu().numpy() * 255).astype(np.uint8)
        bbox = result.boxes.xyxy[0].cpu().numpy().tolist()

        output_dir_path = Path(output_dir)
        output_dir_path.mkdir(parents=True, exist_ok=True)

        mask_path = output_dir_path / f"{image_path_obj.stem}_mask.png"
        cv2.imwrite(str(mask_path), mask)

        return {
            "status": "success",
            "mask_path": str(mask_path.resolve()),
            "bounding_box": bbox,
            "prompt": {"points": points, "labels": labels},
        }


_default_segmenter = Segmenter()


def get_segmenter() -> Segmenter:
    return _default_segmenter


def segment_image(
    image_path: str,
    output_dir: str,
    prompt_text: str | None = None,
    x_coord: float | None = None,
    y_coord: float | None = None,
) -> dict[str, Any]:
    return _default_segmenter.segment(
        image_path=image_path,
        output_dir=output_dir,
        prompt_text=prompt_text,
        x_coord=x_coord,
        y_coord=y_coord,
    )


if __name__ == "__main__":
    # Helpful local smoke run.
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--image-path", required=True)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--prompt-text")
    parser.add_argument("--x-coord", type=float)
    parser.add_argument("--y-coord", type=float)
    args = parser.parse_args()

    print(
        json.dumps(
            segment_image(
                image_path=args.image_path,
                output_dir=args.output_dir,
                prompt_text=args.prompt_text,
                x_coord=args.x_coord,
                y_coord=args.y_coord,
            )
        )
    )
