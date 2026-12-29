"""anoncv: automatic face anonymisation with classical and deep computer vision.

Package map (library code only, no entry points: those live in scripts/):

    utils            seed, logging, config loading
    data             WIDER FACE annotations, split by event, YOLO label I/O
    preprocessing    CLAHE, denoise
    features         handcrafted features: HOG
    detection/       face detection: HOG+SVM (ours), Viola-Jones (reference), fine-tuned YOLO
    postprocess      NMS, box margin, temporal smoothing for video
    anonymize        Gaussian blur, pixelation, solid fill, elliptical mask
    evaluate         IoU, AP, recall-driven operating point, face coverage / leak rate
    pipeline         end-to-end: image or video -> anonymised image or video
"""

__version__ = "0.1.0"
