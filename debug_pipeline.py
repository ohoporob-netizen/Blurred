import asyncio
import time
import yaml
from src.capture.mss_grabber import MSSGrabber
from src.ocr.tesseract_detector import TesseractDetector
from src.nlp.ollama_gemma import OllamaGemmaClassifier


def region_to_str(r):
    # Handle different possible attribute names.
    if hasattr(r, "bbox"):
        return f"bbox={r.bbox} '{r.text}'"
    if hasattr(r, "x1"):
        return f"({r.x1},{r.y1},{r.x2},{r.y2}) '{r.text}'"
    if hasattr(r, "left"):
        return f"({r.left},{r.top},{r.right},{r.bottom}) '{r.text}'"
    if hasattr(r, "x"):
        return f"({r.x},{r.y},{r.w},{r.h}) '{r.text}'"
    return f"attrs={dir(r)} '{r.text}'"


async def main():
    with open("config/rules.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    rules = cfg.get("rules", [])
    print(f"Loaded {len(rules)} rules")

    grabber = MSSGrabber()
    detector = TesseractDetector()
    classifier = OllamaGemmaClassifier(model="gemma2:2b")

    print("Grabbing one frame...")
    t0 = time.time()
    frame = grabber.grab()
    print(f"  capture: {time.time()-t0:.2f}s  shape={frame.shape}")

    print("Running OCR...")
    t0 = time.time()
    regions = detector.detect(frame)
    print(f"  ocr: {time.time()-t0:.2f}s  regions={len(regions)}")
    for i, r in enumerate(regions[:20]):
        print(f"    [{i}] id={r.id} {region_to_str(r)}")

    if regions:
        print("Classifying first 10 regions with Gemma...")
        batch = regions[:10]
        t0 = time.time()
        flagged = await classifier.classify(batch, rules)
        print(f"  classify: {time.time()-t0:.2f}s  flagged_ids={flagged}")
        for r in batch:
            mark = "FLAGGED" if r.id in flagged else "ok"
            print(f"    [{mark}] id={r.id} '{r.text}'")
    else:
        print("No text found; nothing to classify.")


if __name__ == "__main__":
    asyncio.run(main())