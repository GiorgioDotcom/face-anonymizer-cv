"""Smoke tests: geometry, data parsing, anonymisation and metrics behave as expected (pytest)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anoncv.anonymize import anonymization_mask, anonymize  # noqa: E402
from anoncv.data import read_wider_annotations, read_yolo_labels, split_by_group, to_yolo_lines  # noqa: E402
from anoncv.evaluate import (average_precision, face_coverage, leak_rate, match_detections,  # noqa: E402
                             threshold_for_recall)
from anoncv.postprocess import TemporalSmoother, expand_boxes, iou, iou_matrix, nms  # noqa: E402
from anoncv.preprocessing import apply_clahe, preprocess  # noqa: E402
from anoncv.utils import load_config  # noqa: E402

CFG = load_config()


def test_iou_identical_and_disjoint():
    a = np.array([0, 0, 10, 10])
    assert iou(a, a) == 1.0
    assert iou(a, np.array([20, 20, 30, 30])) == 0.0
    assert abs(iou(a, np.array([5, 0, 15, 10])) - 1 / 3) < 1e-9


def test_nms_removes_duplicate():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]], dtype=float)
    assert nms(boxes, np.array([0.9, 0.8, 0.7]), 0.4) == [0, 2]


def test_split_keeps_events_together_and_drops_nothing():
    items = [f"{i // 5}--Event/img_{i}.jpg" for i in range(100)]
    groups = [x.split("/")[0] for x in items]
    out = split_by_group(items, groups, {"train": 0.85, "val": 0.15})
    assert sum(len(v) for v in out.values()) == len(items) and out["val"]
    seen = {}
    for split, xs in out.items():
        for x in xs:
            assert seen.setdefault(x.split("/")[0], split) == split


def test_wider_parser_handles_invalid_and_empty(tmp_path):
    txt = tmp_path / "gt.txt"
    txt.write_text(
        "0--Parade/a.jpg\n2\n"
        "10 20 30 40 0 0 0 0 0 0\n"
        "5 5 8 8 0 0 0 1 0 0\n"          # invalid -> dropped
        "1--Handshaking/b.jpg\n0\n"
        "0 0 0 0 0 0 0 0 0 0\n"          # zero faces still has one line
        "2--Demonstration/c.jpg\n1\n"
        "1 1 4 6 2 0 0 0 1 0\n")
    ann = read_wider_annotations(txt)
    assert ann["0--Parade/a.jpg"]["boxes"].tolist() == [[10, 20, 40, 60]]
    assert len(ann["1--Handshaking/b.jpg"]["boxes"]) == 0
    assert ann["2--Demonstration/c.jpg"]["attrs"][0, 0] == 2  # blur attribute kept


def test_yolo_round_trip(tmp_path):
    boxes = np.array([[10, 20, 40, 60], [0, 0, 100, 50]], dtype=float)
    (tmp_path / "x.txt").write_text("\n".join(to_yolo_lines(boxes, 200, 100)))
    assert np.allclose(read_yolo_labels(tmp_path / "x.txt", 200, 100), boxes, atol=1e-3)


def test_merge_scales_keeps_only_small_boxes_of_the_fine_pass():
    from anoncv.postprocess import merge_scales

    coarse = (np.array([[0.0, 0, 300, 300]]), np.array([0.9]))
    fine = (np.array([[500.0, 500, 520, 520], [400, 0, 900, 500]]), np.array([0.5, 0.8]))
    boxes, scores = merge_scales([coarse, fine], (1000, 1000, 3), 0.1, 0.4)
    assert boxes.tolist() == [[0, 0, 300, 300], [500, 500, 520, 520]] and scores.tolist() == [0.9, 0.5]


def test_preprocess_keeps_shape():
    img = np.random.default_rng(0).integers(0, 255, (120, 90, 3), dtype=np.uint8)
    assert apply_clahe(img).shape == img.shape and preprocess(img, CFG).shape == img.shape


def test_expand_boxes_grows_and_clips():
    out = expand_boxes(np.array([[40, 40, 60, 60], [0, 0, 20, 20]]), 0.5, (100, 100))
    assert out[0].tolist() == [35, 35, 65, 65]
    assert out[1].min() == 0


def test_anonymize_changes_only_the_face():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (100, 100, 3), dtype=np.uint8)
    box = np.array([[30, 30, 70, 70]])
    for method in ("gaussian", "pixelate", "fill"):
        cfg = {**CFG, "anonymization": {**CFG["anonymization"], "method": method, "shape": "rect"}}
        out = anonymize(img, box, cfg)
        assert np.array_equal(out[:30], img[:30]) and np.array_equal(out[:, 70:], img[:, 70:])
        assert out[30:70, 30:70].std() < img[30:70, 30:70].std()  # face detail destroyed
    mask = anonymization_mask(img.shape, box, "ellipse")
    assert mask[50, 50] and not mask[30, 30]  # ellipse leaves the box corners untouched


def test_temporal_smoother_keeps_missed_face():
    s = TemporalSmoother(keep_frames=2, match_iou=0.3)
    face = np.array([[10, 10, 30, 30]], dtype=float)
    assert len(s.update(face)) == 1
    assert len(s.update(np.zeros((0, 4)))) == 1   # missed: still hidden
    assert len(s.update(np.zeros((0, 4)))) == 1
    assert len(s.update(np.zeros((0, 4)))) == 0   # gone after keep_frames


def test_ap_and_recall_operating_point():
    gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=float)
    pred = np.array([[0, 0, 10, 10], [50, 50, 60, 60], [20, 20, 30, 30]], dtype=float)
    tp, scores, n = match_detections(pred, np.array([0.9, 0.8, 0.7]), gt)
    assert average_precision(match_detections(gt.copy(), np.array([0.9, 0.8]), gt)[0], 2) == 1.0
    op = threshold_for_recall(tp, scores, n, target=1.0)
    assert op["threshold"] == 0.7 and op["recall"] == 1.0 and abs(op["precision"] - 2 / 3) < 1e-9


def test_coverage_and_leak_rate():
    gt = np.array([[0, 0, 20, 20], [50, 50, 70, 70]])
    cov = face_coverage(gt, np.array([[0, 0, 20, 20]]), (100, 100), shape="rect")
    assert cov.tolist() == [1.0, 0.0] and leak_rate(cov) == 0.5


def test_viola_jones_runs_on_blank_image():
    from anoncv.detection.classical import viola_jones

    boxes, scores = viola_jones(CFG)(np.full((200, 200, 3), 128, np.uint8))
    assert boxes.shape == (0, 4) and scores.shape == (0,)


def test_hog_svm_finds_the_pattern():
    """End-to-end classical path on a synthetic 'face' (a ring) vs noise."""
    import cv2

    from anoncv.detection import classical

    rng = np.random.default_rng(0)

    def noise(n=64):
        return rng.integers(90, 130, (n, n, 3), dtype=np.uint8)

    def ring(n=64):
        p = noise(n)
        cv2.circle(p, (n // 2, n // 2), n // 3, (255, 255, 255), 4)
        return p

    clf = classical.train(classical.describe([ring() for _ in range(30)], CFG),
                          classical.describe([noise() for _ in range(60)], CFG), CFG)
    img = noise(160)
    img[48:112, 40:104] = ring()
    boxes, _ = classical.detect(img, clf, CFG)
    assert len(boxes) >= 1 and max(iou(b, np.array([40, 48, 104, 112])) for b in boxes) > 0.5


def test_config_loads():
    assert CFG["data"]["group_by"] == "event"


def test_iou_matrix_matches_scalar_iou():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 50, (12, 2))
    boxes = np.hstack([xy, xy + rng.uniform(1, 30, (12, 2))])
    expected = [[iou(a, b) for b in boxes[5:]] for a in boxes[:5]]
    assert np.allclose(iou_matrix(boxes[:5], boxes[5:]), expected)


def test_ignored_faces_count_neither_way():
    gt, ign = np.array([[0, 0, 10, 10]]), np.array([[50, 50, 60, 60]])
    pred = np.array([[0, 0, 10, 10], [50, 50, 60, 60], [80, 80, 90, 90]], dtype=float)
    tp, _, n = match_detections(pred, np.array([0.9, 0.8, 0.7]), gt, 0.5, ign)
    assert n == 1 and tp.tolist() == [True, False]  # the detection on the ignored face is dropped


def test_size_range_only_counts_faces_in_range():
    gt = np.array([[0, 0, 10, 10], [100, 100, 200, 200]])
    pred = np.array([[0, 0, 10, 10], [100, 100, 200, 200]], dtype=float)
    tp, _, n = match_detections(pred, np.array([0.9, 0.8]), gt, 0.5, None, (50, 300))
    assert n == 1 and tp.tolist() == [True]


def test_decode_image_reads_heic_and_rejects_garbage():
    import io

    import pytest
    from PIL import Image
    from pillow_heif import register_heif_opener

    from anoncv.preprocessing import decode_image

    register_heif_opener()
    buf = io.BytesIO()
    Image.new("RGB", (120, 80), (200, 30, 30)).save(buf, "HEIF")
    img = decode_image(buf.getvalue())
    assert img.shape == (80, 120, 3) and img[40, 60, 2] > 150 > img[40, 60, 0]  # BGR: red is last
    with pytest.raises(ValueError):
        decode_image(b"not an image")
