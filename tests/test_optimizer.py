import torch

from clause_opt import ClauseOpt


def test_auto_routes_matrix_and_vector_and_updates_both():
    matrix = torch.nn.Parameter(torch.randn(8, 8))
    vector = torch.nn.Parameter(torch.randn(8))
    optimizer = ClauseOpt([matrix, vector], lr=1e-2, weight_decay=0.0)
    matrix_before = matrix.detach().clone()
    vector_before = vector.detach().clone()

    (matrix.square().mean() + vector.square().mean()).backward()
    optimizer.step()

    assert not torch.equal(matrix, matrix_before)
    assert not torch.equal(vector, vector_before)
    assert torch.isfinite(matrix).all()
    assert torch.isfinite(vector).all()
    assert "momentum_buffer" in optimizer.state[matrix]
    assert "exp_avg" in optimizer.state[vector]


def test_explicit_adaptive_group_for_embedding_matrix():
    embedding = torch.nn.Parameter(torch.randn(12, 6))
    optimizer = ClauseOpt(
        [{"params": [embedding], "algorithm": "adaptive"}],
        lr=1e-2, weight_decay=0.0,
    )
    embedding.grad = torch.ones_like(embedding)
    optimizer.step()
    assert "exp_avg" in optimizer.state[embedding]
    assert "momentum_buffer" not in optimizer.state[embedding]


def test_matrix_algorithm_rejects_non_matrix_parameter():
    vector = torch.nn.Parameter(torch.randn(5))
    optimizer = ClauseOpt(
        [{"params": [vector], "algorithm": "matrix"}], lr=1e-3
    )
    vector.grad = torch.ones_like(vector)
    try:
        optimizer.step()
    except ValueError as exc:
        assert "2-D" in str(exc)
    else:
        raise AssertionError("Expected ValueError")


def test_state_dict_round_trip():
    parameter = torch.nn.Parameter(torch.randn(4, 4))
    optimizer = ClauseOpt([parameter], lr=1e-3)
    parameter.grad = torch.randn_like(parameter)
    optimizer.step()

    saved = optimizer.state_dict()
    second_parameter = torch.nn.Parameter(parameter.detach().clone())
    second_optimizer = ClauseOpt([second_parameter], lr=1e-3)
    second_optimizer.load_state_dict(saved)
    assert "momentum_buffer" in second_optimizer.state[second_parameter]


def test_trust_region_keeps_update_finite():
    parameter = torch.nn.Parameter(torch.zeros(4, 4))
    optimizer = ClauseOpt(
        [parameter], lr=1.0, weight_decay=0.0, max_update_ratio=0.01
    )
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    assert torch.isfinite(parameter).all()
