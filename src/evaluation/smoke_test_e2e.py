"""End-to-end smoke test for trained multimodal inference engine."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from app.backend.inference import BiodiversityPredictor

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    pred = BiodiversityPredictor()
    # Test 1: Known animal image (Indian Peafowl from test split)
    import csv
    with (ROOT / "datasets" / "splits" / "unified_test.csv").open(encoding="utf-8-sig", newline="") as fh:
        test_rows = list(csv.DictReader(fh))
    sample_known = test_rows[0]
    res_known = pred.predict_image(Image.open(ROOT / sample_known["relative_image_path"]))
    print("KNOWN IMAGE TEST:", sample_known["scientific_name"], "->", res_known["status"], "top1:", res_known["predictions"][0])

    # Test 2: Unseen out-of-distribution image (WildINTEL Spain camera-trap)
    p5h = ROOT / "datasets" / "phase5h" / "camera_trap" / "wildintel_camtrapdp" / "images"
    unk_img = sorted(p5h.glob("*.JPEG"))[0]
    res_unk = pred.predict_image(Image.open(unk_img))
    print("UNSEEN CAMERA-TRAP TEST:", unk_img.name, "->", res_unk["status"], "top1:", res_unk["predictions"][0])

    # Test 3: Known audio clip from audio test split
    with (ROOT / "datasets" / "splits" / "audio_test.csv").open(encoding="utf-8-sig", newline="") as fh:
        aud_rows = list(csv.DictReader(fh))
    sample_aud = aud_rows[0]
    res_aud = pred.predict_audio(ROOT / sample_aud["relative_audio_path"])
    print("AUDIO TEST:", sample_aud["class_label"], "->", res_aud["status"], "top1:", res_aud["predictions"][0])

    out = {"known_image": res_known, "unseen_camera_trap": res_unk, "audio_test": res_aud}
    (ROOT / "experiments" / "smoke_test_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("SMOKE TEST PASSED & SAVED to experiments/smoke_test_results.json")


if __name__ == "__main__":
    main()
