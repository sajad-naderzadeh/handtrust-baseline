from src.splits import make_split


def test_split_is_disjoint_and_deterministic():
    identities = {f"person_{i:02d}": [f"person_{i:02d}/session_1/{j}.png" for j in range(6)] for i in range(12)}
    first = make_split(identities, seed=17)
    second = make_split(identities, seed=17)
    assert first == second
    groups = [set(first["identities"][name]) for name in ("train", "val", "test")]
    assert not groups[0] & groups[1]
    assert not groups[0] & groups[2]
    assert not groups[1] & groups[2]
    assert set.union(*groups) == set(identities)
