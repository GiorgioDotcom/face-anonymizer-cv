"""Face detection, three detectors compared in the report.

classical   HOG features + linear SVM over a sliding window and an image pyramid (trained by us)
            Viola-Jones Haar cascade shipped with OpenCV (pre-trained reference baseline)
deep        YOLOv8 pre-trained on COCO (no face class), fine-tuned on WIDER FACE

Every detector exposes the same contract: `fn(img_bgr) -> (boxes (N, 4) x1 y1 x2 y2, scores (N,))`,
so the pipeline and the evaluation can swap them freely.
"""
