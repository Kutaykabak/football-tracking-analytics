import numpy as np

from src.futbol.teams import cluster_teams, map_to_gt, torso_colour

GREEN = (40, 140, 50)


def _crop_scene(kit, h=60, w=30, size=(200, 200)):
    img = np.zeros((*size, 3), np.uint8)
    img[:] = GREEN
    y0, x0 = 50, 80
    img[y0:y0 + h, x0:x0 + w] = kit
    return img, (x0, y0, w, h)


def test_torso_colour_ignores_grass():
    img, box = _crop_scene((200, 30, 30))
    lab = torso_colour(img, box)
    assert lab is not None and lab[1] > 40


def test_all_green_returns_none():
    img, box = _crop_scene(GREEN)
    assert torso_colour(img, box) is None


def test_cluster_separates_two_kits():
    rng = np.random.default_rng(0)
    feats = []
    for kit in [(200, 30, 30)] * 20 + [(235, 235, 235)] * 20:
        img, box = _crop_scene(np.clip(np.array(kit) + rng.integers(-10, 10, 3), 0, 255))
        feats.append(torso_colour(img, box))
    lab = cluster_teams(feats)
    assert set(lab) == {0, 1}
    assert len(set(lab[:20])) == 1 and len(set(lab[20:])) == 1 and lab[0] != lab[20]


def test_too_few_detections_unassigned():
    img, box = _crop_scene((200, 30, 30))
    feats = [torso_colour(img, box)] * 6 + [None]
    assert (cluster_teams(feats) == -1).all()


def test_none_feature_unassigned():
    img_r, box = _crop_scene((200, 30, 30))
    img_w, _ = _crop_scene((235, 235, 235))
    feats = [torso_colour(img_r, box)] * 10 + [torso_colour(img_w, box)] * 10 + [None]
    lab = cluster_teams(feats)
    assert lab[-1] == -1 and set(lab[:-1]) == {0, 1}


def test_map_to_gt_flips_labels():
    cl = np.array([0, 0, 0, 1, 1, 1, -1])
    gt = np.array(["right", "right", "right", "left", "left", "left", "left"], dtype=object)
    team, wrong = map_to_gt(cl, gt)
    assert list(team[:6]) == list(gt[:6]) and team[6] is None
    assert wrong == 0.0
    team, wrong = map_to_gt(np.array([0, 0, 1, 1]), np.array(["left", "right", "right", "right"], dtype=object))
    assert wrong == 0.25
