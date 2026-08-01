import importlib

import torch


def test_module_import_has_no_training_side_effects(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    module = importlib.import_module("notebooks.notebook_pytorch_minist")

    assert hasattr(module, "CNN")
    assert not (tmp_path / "mnist").exists()


def test_cnn_returns_logits_for_each_image():
    module = importlib.import_module("notebooks.notebook_pytorch_minist")
    model = module.CNN()

    logits = model(torch.zeros(3, 1, 28, 28))

    assert logits.shape == (3, 10)
