from benchmarks.compare_optimizers import make_data


def test_make_data_is_deterministic_and_targets_match_inputs():
    first = make_data(seed=7, batches=2, batch_size=3, seq=4, vocab=11)
    second = make_data(seed=7, batches=2, batch_size=3, seq=4, vocab=11)

    assert len(first) == 2
    for (tokens_a, targets_a), (tokens_b, targets_b) in zip(first, second):
        assert tokens_a.shape == (3, 4)
        assert targets_a.shape == (3, 4)
        assert (tokens_a == tokens_b).all()
        assert (targets_a == targets_b).all()
        assert ((tokens_a + 1) % 11 == targets_a).all()
