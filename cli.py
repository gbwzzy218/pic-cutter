from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import os
import sys
import warnings


def _silence_logs() -> None:
    logging.disable(logging.CRITICAL)
    os.environ["ULTRALYTICS_VERBOSE"] = "False"
    warnings.filterwarnings("ignore")


def main() -> int:
    parser = argparse.ArgumentParser(description="SAM segmentation CLI")
    parser.add_argument("--image-path", required=True)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--prompt-text")
    parser.add_argument("--x-coord", type=float)
    parser.add_argument("--y-coord", type=float)

    args = parser.parse_args()
    _silence_logs()

    stdout_buffer = io.StringIO()
    stderr_buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout_buffer), contextlib.redirect_stderr(stderr_buffer):
            from segmenter import segment_image

            result = segment_image(
                image_path=args.image_path,
                output_dir=args.output_dir,
                prompt_text=args.prompt_text,
                x_coord=args.x_coord,
                y_coord=args.y_coord,
            )
        sys.stdout.write(json.dumps(result, separators=(",", ":")))
        return 0
    except Exception as exc:  # noqa: BLE001
        error_payload = {"status": "error", "error": str(exc)}
        sys.stdout.write(json.dumps(error_payload, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
