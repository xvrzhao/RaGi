// macOS Vision OCR helper used by pdf_rag.ocr.
// Usage: vision_ocr <image.png> [languages,comma,separated] [accurate|fast]
// Output: JSON {width, height, results:[{text, confidence, bbox_normalized, bbox_pixels}]}
// Coordinates in bbox_pixels use an image coordinate system with origin at top-left.

import Foundation
import Vision
import AppKit

let args = CommandLine.arguments
guard args.count >= 2 else {
    fputs("usage: vision_ocr <image> [langs] [fast|accurate]\n", stderr)
    exit(2)
}
let url = URL(fileURLWithPath: args[1])
let langs = args.count > 2 && !args[2].isEmpty
    ? args[2].split(separator: ",").map(String.init)
    : ["zh-Hans", "en-US"]
let levelStr = args.count > 3 ? args[3] : "accurate"

guard let img = NSImage(contentsOf: url),
      let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    fputs("cannot load image: \(url.path)\n", stderr)
    exit(1)
}

let req = VNRecognizeTextRequest()
req.recognitionLevel = levelStr == "fast" ? .fast : .accurate
req.recognitionLanguages = langs
req.usesLanguageCorrection = true
req.revision = VNRecognizeTextRequestRevision3

let handler = VNImageRequestHandler(cgImage: cg, options: [:])
do {
    try handler.perform([req])
} catch {
    fputs("OCR failed: \(error)\n", stderr)
    exit(1)
}

var out: [[String: Any]] = []
for obs in (req.results ?? []) {
    guard let best = obs.topCandidates(1).first else { continue }
    let b = obs.boundingBox
    var candidates: [[String: Any]] = []
    for c in obs.topCandidates(3) {
        candidates.append(["text": c.string, "confidence": c.confidence])
    }
    out.append([
        "text": best.string,
        "confidence": best.confidence,
        "bbox_normalized": [b.minX, 1.0 - b.maxY, b.maxX, 1.0 - b.minY],
        "bbox_pixels": [
            b.minX * CGFloat(cg.width),
            (1.0 - b.maxY) * CGFloat(cg.height),
            b.maxX * CGFloat(cg.width),
            (1.0 - b.minY) * CGFloat(cg.height)
        ],
        "candidates": candidates
    ])
}

let data = try JSONSerialization.data(
    withJSONObject: ["width": cg.width, "height": cg.height, "results": out],
    options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
)
FileHandle.standardOutput.write(data)
