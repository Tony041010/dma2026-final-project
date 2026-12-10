import numpy as np

from block_repair.mixing import diagnose


def test_mixing_checks_distinguish_iid_from_separated_chains():
    rng = np.random.default_rng(20)
    independent = rng.normal(size=(4, 512))
    report = diagnose(independent)
    assert report["rank_split_rhat"] < 1.02
    assert report["bulk_ess"] > 1000
    separated = independent + np.arange(4)[:, None] * 3
    bad = diagnose(separated)
    assert bad["rank_split_rhat"] > 1.2
    assert bad["bulk_ess"] < report["bulk_ess"]
    assert diagnose(np.ones((4, 16)))["status"] == "constant_observable"
