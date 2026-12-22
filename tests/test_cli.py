import json
import numpy as np
import pytest

from proxfill import proxfill
from proxfill.__main__ import main


@pytest.mark.parametrize("layout", ["HWC", "CHW"])
def test_files(tmp_path, layout, capsys):
    x, y, m = [tmp_path / p for p in ("x.npy", "y.npy", "m.npy")]
    xyz = np.zeros((3, 1, 5), dtype=np.float32)
    xyz[:, 0, 1] = [-0.01, 0.3, 1.5]
    def convert(z):
        return z if layout == "CHW" else np.moveaxis(z, 0, 2)
    np.save(x, convert(xyz))
    main([str(x), str(y), "--layout", layout, "--mask", str(m), "--tau", "1"])
    assert json.loads(capsys.readouterr().out) == dict(pixels=5, invalid=4, copied=2, remaining=2)
    np.testing.assert_array_equal(np.load(x), convert(xyz))
    np.testing.assert_array_equal(np.load(y), convert(proxfill(xyz, 1)))
    assert np.load(y).dtype == xyz.dtype
    np.testing.assert_array_equal(np.load(m), [[True, False, True, False, False]])


@pytest.mark.parametrize("args", [["x.npy"], ["y.npy", "--mask", "x.npy"], ["y.npy", "--mask", "y.npy"],
                                  ["y.npy", "--tau", "nan"], ["y.npy", "--tau", "-1"],
                                  ["y.npy", "--layout", "HWC"], ["y.npz"]])
def test_fail_safe(tmp_path, monkeypatch, args):
    monkeypatch.chdir(tmp_path)
    xyz = np.zeros((3, 5, 7))
    np.save("x.npy", xyz)
    with pytest.raises(SystemExit) as err:
        main(["x.npy"] + args)
    assert err.value.code == 2
    np.testing.assert_array_equal(np.load("x.npy"), xyz)
    assert [f.name for f in tmp_path.iterdir()] == ["x.npy"]


def test_no_pickle(tmp_path):
    path = tmp_path / "objects.npy"
    np.save(path, np.array([{}], dtype=object))
    with pytest.raises(SystemExit):
        main([str(path), str(tmp_path / "y.npy")])
    assert not (tmp_path / "y.npy").exists()
