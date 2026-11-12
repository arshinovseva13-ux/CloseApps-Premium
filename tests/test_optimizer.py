import pytest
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
    with pytest.raises(ValueError, match="2-D"):
        optimizer.step()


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


def test_trust_region_keeps_update_finite_for_zero_parameter():
    parameter = torch.nn.Parameter(torch.zeros(4, 4))
    optimizer = ClauseOpt(
        [parameter], lr=1.0, weight_decay=0.0, max_update_ratio=0.01
    )
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    assert torch.isfinite(parameter).all()
    assert torch.linalg.vector_norm(parameter) <= 0.01 * 1e-8 * 1.001


def test_closure_returns_loss_and_updates_parameter():
    parameter = torch.nn.Parameter(torch.tensor([2.0]))
    optimizer = ClauseOpt([parameter], lr=1e-2, weight_decay=0.0)

    def closure():
        optimizer.zero_grad()
        loss = parameter.square().sum()
        loss.backward()
        return loss

    loss = optimizer.step(closure)
    assert loss.item() == pytest.approx(4.0)
    assert parameter.item() < 2.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lr": float("nan")},
        {"eps": float("inf")},
        {"weight_decay": -1.0},
        {"betas": (0.9, 1.0)},
        {"momentum": 1.0},
        {"matrix_steps": 0},
        {"matrix_lr_scale": float("nan")},
        {"max_update_ratio": 0.0},
        {"algorithm": "unknown"},
    ],
)
def test_rejects_invalid_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        ClauseOpt([torch.nn.Parameter(torch.ones(2, 2))], **kwargs)


def test_rectangular_matrix_update_is_finite():
    parameter = torch.nn.Parameter(torch.randn(5, 9))
    optimizer = ClauseOpt([parameter], lr=1e-3, weight_decay=0.0)
    parameter.grad = torch.randn_like(parameter)
    optimizer.step()
    assert torch.isfinite(parameter).all()


def test_sparse_gradients_are_rejected():
    parameter = torch.nn.Parameter(torch.ones(4))
    optimizer = ClauseOpt([parameter], lr=1e-3)
    parameter.grad = torch.sparse_coo_tensor(
        torch.tensor([[1]]), torch.tensor([1.0]), size=(4,)
    )
    with pytest.raises(RuntimeError, match="sparse gradients"):
        optimizer.step()


def test_invalid_parameter_group_algorithm_is_rejected():
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    optimizer = ClauseOpt(
        [{"params": [parameter], "algorithm": "not-an-algorithm"}],
        lr=1e-3,
    )
    parameter.grad = torch.ones_like(parameter)
    with pytest.raises(ValueError, match="algorithm must be"):
        optimizer.step()


def test_nesterov_must_be_boolean():
    with pytest.raises(ValueError, match="nesterov"):
        ClauseOpt([torch.nn.Parameter(torch.ones(2, 2))], nesterov=1)


def test_matrix_steps_rejects_boolean():
    with pytest.raises(ValueError, match="matrix_steps"):
        ClauseOpt([torch.nn.Parameter(torch.ones(2, 2))], matrix_steps=True)


def test_parameters_without_gradients_are_untouched():
    parameter = torch.nn.Parameter(torch.ones(3))
    optimizer = ClauseOpt([parameter], lr=1e-2)
    before = parameter.detach().clone()
    optimizer.step()
    assert torch.equal(parameter, before)
    assert len(optimizer.state) == 0
