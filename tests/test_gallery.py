import numpy as np

from faceguard.models.recognition import InMemoryGallery


def unit(rng, n=1):
    v = rng.standard_normal((n, 512)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_add_and_search_returns_best_user():
    rng = np.random.default_rng(0)
    alice, bob = unit(rng, 3), unit(rng, 2)
    gallery = InMemoryGallery()
    gallery.add("alice", alice)
    gallery.add("bob", bob)
    match = gallery.search(alice[1])
    assert match.user_id == "alice" and match.score > 0.99
    assert [u for u, _ in match.top_k] == ["alice", "bob"]


def test_several_templates_best_score_wins():
    rng = np.random.default_rng(1)
    gallery = InMemoryGallery()
    t = unit(rng, 3)
    gallery.add("alice", t[:1])
    gallery.add("alice", t[1:])  # adding again appends templates
    assert len(gallery.templates["alice"]) == 3
    assert gallery.search(t[2]).score > 0.99


def test_stranger_scores_low():
    rng = np.random.default_rng(2)
    gallery = InMemoryGallery()
    for i in range(5):
        gallery.add(f"u{i}", unit(rng, 3))
    assert gallery.search(unit(rng)[0]).score < 0.3  # random 512-d vectors are ~orthogonal


def test_empty_gallery():
    match = InMemoryGallery().search(np.ones(512, dtype=np.float32))
    assert match.user_id is None and match.top_k == []


def test_save_and_load(tmp_path):
    rng = np.random.default_rng(3)
    alice, bob = unit(rng, 2), unit(rng, 1)
    gallery = InMemoryGallery()
    gallery.add("alice", alice)
    gallery.add("bob", bob)
    path = tmp_path / "g.npz"
    gallery.save(path)

    loaded = InMemoryGallery()
    loaded.load(path)
    assert set(loaded.templates) == {"alice", "bob"}
    assert loaded.templates["alice"].shape == (2, 512)
    assert loaded.search(bob[0]).user_id == "bob"
