import asyncio
import yaml
import time
import logging

from src.capture.mss_grabber import MSSGrabber
from src.ocr.tesseract_detector import TesseractDetector
from src.nlp.ollama_gemma import OllamaGemmaClassifier
from src.mask.blur_renderer import BlurRenderer
from src.output.unity_capture_sink import UnityCaptureSink

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


async def process_frame(grabber, detector, classifier, renderer, sink, rules):
    t0 = time.perf_counter()
    frame = grabber.grab()
    t_capture = time.perf_counter() - t0

    t0 = time.perf_counter()
    regions = detector.detect(frame)
    t_ocr = time.perf_counter() - t0

    t_classify = 0.0
    flagged_ids = []
    if regions:
        batch = regions[:30]
        t0 = time.perf_counter()
        flagged_ids = await classifier.classify(batch, rules)
        t_classify = time.perf_counter() - t0

    flagged_regions = [r for r in regions if r.id in flagged_ids]
    masked = renderer.render(frame, flagged_regions)

    sink.send(masked)

    return {
        "capture": t_capture,
        "ocr": t_ocr,
        "classify": t_classify,
        "regions": len(regions),
        "flagged": len(flagged_regions),
    }


async def main():
    with open("config/rules.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    rules = config["rules"]
    output_width = config.get("output_width", 1280)
    output_height = config.get("output_height", 720)
    fps = config.get("fps", 10)

    grabber = MSSGrabber(monitor_index=1)
    detector = TesseractDetector()
    classifier = OllamaGemmaClassifier(model="gemma2:2b")
    renderer = BlurRenderer(mode="blur")
    sink = UnityCaptureSink(
        width=output_width,
        height=output_height,
        fps=fps,
    )

    print(f"RedactCam running at {output_width}x{output_height} @ {fps}fps")
    print("Point Zoom/Meet at the 'OBS Virtual Camera' device.")

    try:
        while True:
            try:
                stats = await process_frame(
                    grabber,
                    detector,
                    classifier,
                    renderer,
                    sink,
                    rules,
                )
            except Exception as e:
                print(f"frame error: {e}")
                await asyncio.sleep(0.1)
                continue

            print(
                "regions=%3d | flagged=%2d | capture=%.2fs | ocr=%.2fs | classify=%.2fs"
                % (
                    stats["regions"],
                    stats["flagged"],
                    stats["capture"],
                    stats["ocr"],
                    stats["classify"],
                )
            )
    except KeyboardInterrupt:
        print("Shutting down...")
    finally:
        grabber.close()
        sink.close()


if __name__ == "__main__":
    asyncio.run(main())