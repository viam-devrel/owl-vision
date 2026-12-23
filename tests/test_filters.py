from owl.filters import Det, filter_dets


def f(dets, conf=0.0, nms=0.3, cap=50):
    return filter_dets(dets, conf, nms, cap)


def labels(dets):
    return [d.label for d in dets]


def test_min_confidence():
    dets = [Det("a", 0.09, 0, 0, 10, 10), Det("b", 0.1, 50, 50, 60, 60)]
    assert labels(f(dets, conf=0.1)) == ["b"]


def test_nms_class_agnostic():
    mug = Det("mug", 0.4, 0, 0, 10, 10)
    assert labels(f([mug, Det("cup", 0.3, 0, 0, 10, 12.5)])) == ["mug"]  # IoU 0.8
    assert labels(f([mug, Det("cup", 0.3, 0, 6, 10, 16)])) == ["mug", "cup"]  # IoU 0.25


def test_group_box_dropped():
    small = [Det("s1", 0.8, 10, 10, 20, 20), Det("s2", 0.8, 60, 60, 70, 70)]
    assert "big" not in labels(f([Det("big", 0.9, 0, 0, 100, 100)] + small))
    assert "big" in labels(f([Det("big", 0.9, 0, 0, 100, 100), small[0]]))


def test_part_box_dropped():
    big = Det("big", 0.5, 0, 0, 100, 100)
    assert labels(f([big, Det("p", 0.9, 90.5, 40, 100.5, 50)])) == ["big"]  # 95 % inside
    assert labels(f([big, Det("p", 0.9, 91.5, 40, 101.5, 50)])) == ["p", "big"]  # 85 % inside


def test_cap():
    dets = [Det(str(i), i / 100, (i % 10) * 20, (i // 10) * 20, (i % 10) * 20 + 10, (i // 10) * 20 + 10) for i in range(60)]
    out = f(dets, cap=50)
    assert labels(out) == [str(i) for i in range(59, 9, -1)]


def test_order_nms_before_group():
    dets = [
        Det("big", 0.9, 0, 0, 100, 100),
        Det("a", 0.5, 10, 10, 30, 30),
        Det("b", 0.4, 10, 10, 30, 31),  # IoU ~0.95 with a
    ]
    assert "big" in labels(f(dets))


def test_mutual_group_cluster_keeps_two():
    dets = [
        Det("a", 0.9, 0, 0, 10, 10),
        Det("b", 0.8, 4, 4, 14, 14),
        Det("c", 0.7, 2, 2, 12, 12),
    ]
    assert len(f(dets, nms=0.6)) == 2


def test_mutual_near_duplicates_keep_one():
    dets = [Det("a", 0.5, 0, 0, 10, 10), Det("b", 0.4, 0, 0, 10, 9.5)]
    assert labels(f(dets, nms=1.0)) == ["a"]
    same = [Det("a", 0.5, 0, 0, 10, 10), Det("b", 0.4, 0, 0, 10, 10)]
    assert labels(f(same, nms=1.0)) == ["a"]


def test_group_ignores_low_scoring_text_boxes():
    flyer = Det("flyer", 0.2, 0, 0, 100, 100)
    text = [Det("t1", 0.12, 10, 10, 20, 20), Det("t2", 0.12, 60, 60, 70, 70)]
    assert labels(f([flyer] + text)) == ["flyer"]  # text is a part box; the flyer is not a group
