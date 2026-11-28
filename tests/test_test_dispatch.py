import contextlib
import importlib
import os
import runpy
import sys
import types

import numpy as np
import pytest


class _FakeTensor:
    def __init__(self, data):
        self._arr = np.asarray(data, dtype=np.float32)

    @property
    def shape(self):
        return self._arr.shape

    def to(self, *args, **kwargs):
        return self

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._arr

    def view(self, *shape):
        return _FakeTensor(self._arr.reshape(*shape))

    def __getitem__(self, item):
        val = self._arr[item]
        if isinstance(val, np.ndarray):
            return _FakeTensor(val)
        return _FakeTensor(np.asarray(val))

    def __setitem__(self, key, value):
        val = value._arr if isinstance(value, _FakeTensor) else value
        self._arr[key] = val

    def __float__(self):
        return float(np.asarray(self._arr).item())

    def __add__(self, other):
        o = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr + o)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        o = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr - o)

    def __mul__(self, other):
        o = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr * o)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        o = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr / o)

    def __pow__(self, power):
        return _FakeTensor(self._arr ** power)


def _install_fake_ml_modules(monkeypatch):
    torch_mod = types.ModuleType("torch")
    nn_mod = types.ModuleType("torch.nn")
    functional_mod = types.ModuleType("torch.nn.functional")
    optim_mod = types.ModuleType("torch.optim")
    utils_mod = types.ModuleType("torch.utils")
    data_mod = types.ModuleType("torch.utils.data")

    class _Module:
        def __init__(self, *args, **kwargs):
            pass

        def to(self, *args, **kwargs):
            return self

        def load_state_dict(self, state):
            pass

        def eval(self):
            return self

        def __call__(self, *args, **kwargs):
            return self.forward(*args, **kwargs)

    class _MSELoss:
        def __call__(self, pred, target):
            return _FakeTensor(np.mean((pred._arr - target._arr) ** 2))

    class _BCELoss:
        def __call__(self, pred, target):
            return _FakeTensor(np.mean((pred._arr - target._arr) ** 2))

    nn_mod.Module = _Module
    nn_mod.LSTM = _Module
    nn_mod.LSTMCell = _Module
    nn_mod.Linear = _Module
    nn_mod.Sequential = _Module
    nn_mod.ReLU = _Module
    nn_mod.Hardtanh = _Module
    nn_mod.Softmax = _Module
    nn_mod.MSELoss = _MSELoss
    nn_mod.BCELoss = _BCELoss

    class _Dataset:
        pass

    class _DataLoader:
        def __init__(self, dataset, **kwargs):
            self.dataset = dataset

        def __iter__(self):
            return iter(self.dataset)

    data_mod.Dataset = _Dataset
    data_mod.DataLoader = _DataLoader
    utils_mod.data = data_mod

    def _shape_args(shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            return tuple(shape[0])
        return shape

    torch_mod.nn = nn_mod
    torch_mod.optim = optim_mod
    torch_mod.utils = utils_mod
    torch_mod.Tensor = _FakeTensor
    torch_mod.float32 = np.float32
    torch_mod.int64 = np.int64
    torch_mod.load = lambda *args, **kwargs: {}
    torch_mod.no_grad = contextlib.nullcontext
    torch_mod.zeros = lambda *shape, **kwargs: _FakeTensor(np.zeros(_shape_args(shape)))
    torch_mod.ones = lambda *shape, **kwargs: _FakeTensor(np.ones(_shape_args(shape)))
    torch_mod.sqrt = lambda x: _FakeTensor(np.sqrt(x._arr))
    torch_mod.mean = lambda x: _FakeTensor(np.mean(x._arr))
    torch_mod.max = lambda a, b: _FakeTensor(np.maximum(a._arr, b._arr))
    torch_mod.min = lambda a, b: _FakeTensor(np.minimum(a._arr, b._arr))

    tv_mod = types.ModuleType("torchvision")
    tv_transforms = types.ModuleType("torchvision.transforms")
    tv_functional = types.ModuleType("torchvision.transforms.functional")
    tv_transforms.functional = tv_functional
    tv_mod.transforms = tv_transforms
    cv2_mod = types.ModuleType("cv2")

    fakes = {
        "torch": torch_mod,
        "torch.nn": nn_mod,
        "torch.nn.functional": functional_mod,
        "torch.optim": optim_mod,
        "torch.utils": utils_mod,
        "torch.utils.data": data_mod,
        "torchvision": tv_mod,
        "torchvision.transforms": tv_transforms,
        "torchvision.transforms.functional": tv_functional,
        "cv2": cv2_mod,
    }
    for name, mod in fakes.items():
        monkeypatch.setitem(sys.modules, name, mod)

    for pkg in (
        "datasets",
        "datasets.jaad",
        "datasets.jta",
        "datasets.nuscenes",
        "network",
        "utils",
    ):
        if pkg in sys.modules:
            monkeypatch.delitem(sys.modules, pkg)
        else:
            monkeypatch.setitem(sys.modules, pkg, None)
            del sys.modules[pkg]


class _DummyPVLSTM:
    def __init__(self, args):
        self.args = args

    def to(self, device):
        return self

    def load_state_dict(self, state):
        pass

    def eval(self):
        return self

    def __call__(self, speed=None, pos=None, average=False):
        batch = speed.shape[0]
        out_len = self.args.output
        dim = 6 if self.args.is_3D else 4
        speed_preds = _FakeTensor(np.zeros((batch, out_len, dim), dtype=np.float32))
        if "2D_bounding_box" in self.args.task:
            crossing_preds = _FakeTensor(
                np.tile(np.array([0.8, 0.2], dtype=np.float32), (batch, out_len, 1))
            )
            intentions = _FakeTensor(np.zeros((batch,), dtype=np.float32))
            if average:
                return speed_preds, crossing_preds, intentions
            return speed_preds, crossing_preds
        if "attribute" in self.args.task:
            attrib_preds = _FakeTensor(
                np.full((batch, out_len, 3), 0.5, dtype=np.float32)
            )
            return speed_preds, attrib_preds
        return (speed_preds,)


def _run_test_cli(monkeypatch, tmp_path, dataset_name, task, batch_factory):
    _install_fake_ml_modules(monkeypatch)
    datasets = importlib.import_module("datasets")
    network = importlib.import_module("network")

    class _FakeDataset:
        def __init__(self, **kwargs):
            self._batches = [batch_factory()]

        def __iter__(self):
            return iter(self._batches)

    monkeypatch.setattr(datasets, dataset_name, _FakeDataset)
    monkeypatch.setattr(network, "PV_LSTM", _DummyPVLSTM)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "test.py",
            "--data_dir",
            str(tmp_path),
            "--dataset",
            dataset_name,
            "--out_dir",
            str(out_dir),
            "--task",
            task,
            "--input",
            "4",
            "--output",
            "4",
            "--stride",
            "4",
        ],
    )
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    runpy.run_path(os.path.join(repo_root, "test.py"), run_name="__main__")


def test_jaad_2d_test_dispatches_to_test_2d(monkeypatch, tmp_path, capsys):
    def make_jaad_batch():
        obs_s = _FakeTensor(np.zeros((2, 3, 4), dtype=np.float32))
        target_s = _FakeTensor(np.zeros((2, 4, 4), dtype=np.float32))
        obs_p = _FakeTensor(np.full((2, 4, 4), 10.0, dtype=np.float32))
        target_p = _FakeTensor(np.full((2, 4, 4), 10.0, dtype=np.float32))
        target_c = _FakeTensor(
            np.tile(np.array([1.0, 0.0], dtype=np.float32), (2, 4, 1))
        )
        label_c = _FakeTensor(np.zeros((2,), dtype=np.float32))
        return (obs_s, target_s, obs_p, target_p, target_c, label_c)

    _run_test_cli(
        monkeypatch, tmp_path, "jaad", "2D_bounding_box-intention", make_jaad_batch
    )
    captured = capsys.readouterr()
    assert "Testing ..." in captured.out
    assert "int_acc:" in captured.out


@pytest.mark.parametrize(
    "dataset_name,task,has_attrib",
    [
        ("jta", "3D_bounding_box", False),
        ("nuscenes", "3D_bounding_box-attribute", True),
    ],
)
def test_3d_datasets_dispatch_to_test_3d(
    monkeypatch, tmp_path, capsys, dataset_name, task, has_attrib
):
    def make_3d_batch():
        obs_s = _FakeTensor(np.zeros((2, 3, 6), dtype=np.float32))
        target_s = _FakeTensor(np.zeros((2, 4, 6), dtype=np.float32))
        obs_p = _FakeTensor(np.full((2, 4, 6), 2.0, dtype=np.float32))
        target_p = _FakeTensor(np.full((2, 4, 6), 2.0, dtype=np.float32))
        if has_attrib:
            target_a = _FakeTensor(np.full((2, 4, 3), 0.5, dtype=np.float32))
            return (obs_s, target_s, obs_p, target_p, target_a)
        return (obs_s, target_s, obs_p, target_p)

    _run_test_cli(monkeypatch, tmp_path, dataset_name, task, make_3d_batch)
    captured = capsys.readouterr()
    assert "Testing 3D dataset..." in captured.out
