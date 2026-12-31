"""Quick checks on made-up data. Run: python -m pytest tests"""
import numpy as np
import pandas as pd
from PIL import Image

from src.config import CLASSES, IMAGE_SIZE
from src.data import (class_weights, prepare_image, remove_shared_photos,
                      split_by_group)
from src.gradcam import heatmap
from src.metrics import class_scores, flag_scores, threshold_for_sensitivity
from src.models import build_model, unfreeze_top
from src.photo_check import brightness_spread, distances, learn


def fake_table(groups=600, seed=0):
    rng = np.random.default_rng(seed)
    label = rng.choice(CLASSES, groups)
    copies = rng.integers(1, 5, groups)
    return pd.DataFrame({"group": np.repeat([f"g{i}" for i in range(groups)], copies),
                         "label": np.repeat(label, copies)})


def test_no_group_is_in_two_sets():
    table = fake_table()
    table["split"] = split_by_group(table)
    assert (table.groupby("group")["split"].nunique() == 1).all()
    shares = table["split"].value_counts(normalize=True)
    assert abs(shares["train"] - 0.70) < 0.05
    assert abs(shares["test"] - 0.15) < 0.05


def test_shared_photos_leave_training_and_never_test():
    table = pd.DataFrame({"group": ["a", "a", "b", "c", "d"], "split": ["train", "train", "test", "val", "test"]})
    pairs = pd.DataFrame({"first_split": ["train", "test"], "first_group": ["a", "d"],
                          "second_split": ["test", "val"], "second_group": ["b", "c"]})
    result = remove_shared_photos(table, pairs)["split"].tolist()
    assert result == ["unused", "unused", "test", "unused", "test"]


def test_split_is_the_same_every_time():
    table = fake_table()
    assert split_by_group(table).equals(split_by_group(table))


def test_prepare_image_gives_the_model_size():
    image = prepare_image(Image.new("RGBA", (600, 450), "red"))
    assert image.shape == (IMAGE_SIZE, IMAGE_SIZE, 3) and image.dtype == np.uint8


def test_rare_classes_get_larger_weights():
    y = np.array([0] * 100 + [1] * 10)
    for mode in ["soft", "balanced"]:
        weights = class_weights(y, mode)
        assert weights[1] > weights[0]
    assert class_weights(y, "none") is None


def test_threshold_reaches_the_target():
    rng = np.random.default_rng(0)
    is_cancer = rng.random(500) < 0.3
    score = np.where(is_cancer, rng.beta(4, 2, 500), rng.beta(2, 4, 500))
    threshold = threshold_for_sensitivity(is_cancer, score, 0.90)
    assert flag_scores(is_cancer, score, threshold)["sensitivity"] >= 0.90


def test_perfect_answers_score_one():
    y = np.arange(len(CLASSES))
    scores = class_scores(y, np.eye(len(CLASSES)))
    assert scores["macro_f1"] == 1 and scores["cancer_auc"] == 1


def test_models_predict_and_explain():
    image = np.random.default_rng(0).integers(0, 255, (IMAGE_SIZE, IMAGE_SIZE, 3)).astype("uint8")
    for name in ["cnn", "mobilenet", "efficientnet"]:
        model = build_model(name, weights=None)
        output = model.predict(image[None], verbose=0)
        assert output.shape == (1, len(CLASSES)) and abs(output.sum() - 1) < 1e-4
        heat = heatmap(model, image, 0)
        assert heat.min() >= 0 and heat.max() <= 1


def test_batchnorm_stays_frozen():
    model = build_model("mobilenet", weights=None)
    before = len(model.trainable_weights)
    unfreeze_top(model)
    assert len(model.trainable_weights) > before
    backbone = model.get_layer("backbone")
    assert not any(layer.trainable for layer in backbone.layers if "BN" in layer.name or "bn" in layer.name)


def test_photo_check_measures_distance_from_the_training_photos():
    rng = np.random.default_rng(0)
    known = rng.normal(size=(500, 5))
    mean, inverse = learn(known)
    near, far = distances(np.array([[0.0] * 5, [9.0] * 5]), mean, inverse)
    assert near < 1 < far


def test_blank_picture_has_no_brightness_spread():
    blank = np.full((1, 32, 32, 3), 200, dtype=np.uint8)
    assert brightness_spread(blank)[0] < 0.01
