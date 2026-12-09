
import numpy as np
import pytest

from src.protokol.data import _bagi_dan_normalisasi


@pytest.fixture
def data_sintetis():
    rng = np.random.default_rng(2026)

    partisipan = np.repeat(
        ["P01", "P02", "P03", "P04", "P05", "P06"],
        40,
    )

    y = np.tile(np.arange(8), 30)

    X = rng.normal(size=(240, 200, 6)).astype(np.float32)

    # Setiap partisipan memiliki karakteristik nilai berbeda.
    for i, peserta in enumerate(
        ["P01", "P02", "P03", "P04", "P05", "P06"]
    ):
        X[partisipan == peserta] += i * 10

    return X, y, partisipan


def test_split_partisipan_dan_jumlah(data_sintetis):
    X, y, partisipan = data_sintetis

    hasil = _bagi_dan_normalisasi(X, y, partisipan)

    X_train, y_train, X_val, y_val, X_test, y_test = hasil

    assert len(X_train) == 160
    assert len(X_val) == 40
    assert len(X_test) == 40

    assert len(y_train) == 160
    assert len(y_val) == 40
    assert len(y_test) == 40

    # Pastikan kelas validasi dan test tersedia di train.
    assert set(np.unique(y_val)).issubset(set(np.unique(y_train)))
    assert set(np.unique(y_test)).issubset(set(np.unique(y_train)))


def test_normalisasi_hanya_menggunakan_train(data_sintetis):
    X, y, partisipan = data_sintetis

    mask_train = np.isin(
        partisipan, ["P01", "P02", "P03", "P04"]
    )
    mask_val = partisipan == "P05"
    mask_test = partisipan == "P06"

    mean = X[mask_train].mean(axis=(0, 1), keepdims=True)
    std = X[mask_train].std(axis=(0, 1), keepdims=True)
    std[std == 0] = 1.0

    hasil = _bagi_dan_normalisasi(X, y, partisipan)

    X_train, _, X_val, _, X_test, _ = hasil

    expected_train = (X[mask_train] - mean) / std
    expected_val = (X[mask_val] - mean) / std
    expected_test = (X[mask_test] - mean) / std

    np.testing.assert_allclose(X_train, expected_train, rtol=1e-5)
    np.testing.assert_allclose(X_val, expected_val, rtol=1e-5)
    np.testing.assert_allclose(X_test, expected_test, rtol=1e-5)


def test_menolak_data_nan(data_sintetis):
    X, y, partisipan = data_sintetis
    X[0, 0, 0] = np.nan

    with pytest.raises(ValueError, match="NaN atau Inf"):
        _bagi_dan_normalisasi(X, y, partisipan)


def test_menolak_shape_tidak_sesuai(data_sintetis):
    X, y, partisipan = data_sintetis
    X = X[:, :100, :]

    with pytest.raises(ValueError, match="Shape data tidak sesuai"):
        _bagi_dan_normalisasi(X, y, partisipan)
