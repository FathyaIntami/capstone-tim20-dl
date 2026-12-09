
import numpy as np
import pandas as pd
import pytest

from potong_imu import potong_jendela


@pytest.fixture
def data_cutter():
    # 240 kondisi x 3 detik x 100 Hz
    jumlah_sampel = 240 * 3 * 100

    sinyal = np.arange(
        jumlah_sampel * 6,
        dtype=np.float32,
    ).reshape(jumlah_sampel, 6)

    label = pd.DataFrame({
        "gestur": ["dorong ke depan"] * 240,
        "partisipan": ["P01"] * 240,
    })

    return sinyal, label


def test_cutter_menghasilkan_240_jendela(data_cutter):
    sinyal, label = data_cutter

    X, y, partisipan = potong_jendela(sinyal, label)

    assert X.shape == (240, 200, 6)
    assert y.shape == (240,)
    assert partisipan.shape == (240,)


def test_cutter_membuang_satu_detik_awal(data_cutter):
    sinyal, label = data_cutter

    X, _, _ = potong_jendela(sinyal, label)

    # Jendela pertama dimulai pada sampel ke-100.
    np.testing.assert_array_equal(X[0], sinyal[100:300])


def test_cutter_mengikuti_urutan_label(data_cutter):
    sinyal, label = data_cutter

    label.loc[0, "gestur"] = "lambaian"
    label.loc[1, "gestur"] = "geser ke kanan"
    label.loc[0, "partisipan"] = "p02"

    _, y, partisipan = potong_jendela(sinyal, label)

    assert y[0] == "lambaian"
    assert y[1] == "geser ke kanan"
    assert partisipan[0] == "P02"


def test_cutter_menolak_jumlah_label_salah(data_cutter):
    sinyal, label = data_cutter

    with pytest.raises(ValueError, match="Jumlah label bukan 240"):
        potong_jendela(sinyal, label.iloc[:-1])


def test_cutter_menolak_jendela_tidak_lengkap(data_cutter):
    sinyal, label = data_cutter

    sinyal = sinyal[:-1]

    with pytest.raises(ValueError, match="tidak lengkap"):
        potong_jendela(sinyal, label)


def test_cutter_menolak_data_nan(data_cutter):
    sinyal, label = data_cutter

    sinyal[100, 0] = np.nan

    with pytest.raises(ValueError, match="NaN atau Inf"):
        potong_jendela(sinyal, label)
