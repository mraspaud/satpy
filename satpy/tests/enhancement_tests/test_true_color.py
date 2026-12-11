"""Tests for the enhancement configuration of the true color composites."""

import dask.array as da
import numpy as np
import pytest
import xarray as xr

from satpy.enhancements.contrast import cira_stretch
from satpy.enhancements.enhancer import Enhancer, get_enhanced_image

POLAR_SENSORS = ["viirs", "metimage", "modis", "olci", "mersi-1", "mersi-2", "mersi-3", "sgli", "virr"]
GEOSTATIONARY_SENSORS = ["fci", "abi", "ahi", "ami", "seviri", "agri"]

# enhanced values for reflectances of 1%, 2.23%, 3% and 100%
STRETCHED_FROM_ONE_PERCENT = [[0, 0.14464, 0.19813, 0.83051]]
STRETCHED_FROM_DEFAULT = [[-0.17514, 0, 0.06477, 0.83051]]


def _create_true_color(sensor, name="true_color"):
    """Create a true color composite with reflectances of 1%, 2.23%, 3% and 100%."""
    data = np.broadcast_to(np.array([1.0, 2.23, 3.0, 100.0]), (3, 1, 4)).copy()
    return xr.DataArray(da.from_array(data, chunks=2),
                        dims=("bands", "y", "x"),
                        coords={"bands": ["R", "G", "B"]},
                        attrs={"name": name, "standard_name": "true_color", "sensor": sensor, "mode": "RGB"})


def _find_true_color_operations(sensor, name="true_color"):
    enhancer = Enhancer()
    enhancer.add_sensor_enhancements(sensor)
    match = enhancer.enhancement_tree.find_match(name=name, standard_name="true_color", sensor=sensor)
    return match["operations"]


def _find_cira_stretch_kwargs(sensor, name="true_color"):
    operations = _find_true_color_operations(sensor, name)
    assert [operation["method"] for operation in operations] == [cira_stretch]
    return operations[0].get("kwargs", {})


def test_floor_is_passed_from_yaml_kwargs():
    """Test that the floor of the cira stretch can be set in a yaml configuration."""
    config = """
true_color_default:
  standard_name: true_color
  operations:
  - name: cira_stretch
    method: !!python/name:satpy.enhancements.contrast.cira_stretch
    kwargs: {floor: 0.01}
"""
    img = get_enhanced_image(_create_true_color("some_sensor"), enhance=Enhancer(config))

    np.testing.assert_allclose(img.data.sel(bands="R").values, STRETCHED_FROM_ONE_PERCENT, atol=1e-5)


@pytest.mark.parametrize("sensor", POLAR_SENSORS)
def test_polar_true_color_uses_a_floor_of_one_percent(sensor):
    """Test that the true color of the polar imagers is stretched from 1% reflectance."""
    assert _find_cira_stretch_kwargs(sensor) == {"floor": 0.01}

    img = get_enhanced_image(_create_true_color(sensor))

    np.testing.assert_allclose(img.data.sel(bands="G").values, STRETCHED_FROM_ONE_PERCENT, atol=1e-5)


@pytest.mark.parametrize("sensor", GEOSTATIONARY_SENSORS)
def test_geostationary_true_color_keeps_the_default_floor(sensor):
    """Test that the true color of the geostationary imagers is stretched from 2.23% reflectance."""
    assert "floor" not in _find_cira_stretch_kwargs(sensor)

    img = get_enhanced_image(_create_true_color(sensor))

    np.testing.assert_allclose(img.data.sel(bands="G").values, STRETCHED_FROM_DEFAULT, atol=1e-5)


def test_geostationary_true_color_keeps_the_default_floor_after_a_polar_one():
    """Test that enhancing a polar true color does not change the enhancement of the next images."""
    enhancer = Enhancer()
    get_enhanced_image(_create_true_color("viirs"), enhance=enhancer)

    img = get_enhanced_image(_create_true_color("fci"), enhance=enhancer)

    np.testing.assert_allclose(img.data.sel(bands="G").values, STRETCHED_FROM_DEFAULT, atol=1e-5)


@pytest.mark.parametrize(("sensor", "name"), [
    ("viirs", "true_color_lowres"),
    ("viirs", "true_color_lowres_land"),
    ("viirs", "true_color_lowres_marine_tropical"),
    ("viirs", "true_color_surf"),
    ("viirs", "true_color_lowres_surf"),
    ("viirs", "true_color_raw"),
    ("metimage", "true_color_uncorrected"),
    ("modis", "true_color_thin"),
    ("olci", "true_color_land"),
    ("mersi-2", "true_color_raw"),
])
def test_polar_true_color_variants_use_a_floor_of_one_percent(sensor, name):
    """Test that the variants of the true color are stretched as the true color."""
    assert _find_cira_stretch_kwargs(sensor, name=name) == {"floor": 0.01}


@pytest.mark.parametrize("sensor", ["viirs", "modis"])
def test_true_color_crefl_keeps_its_own_enhancement(sensor):
    """Test that the crefl true color, matched by name, is not stretched with the cira stretch."""
    operations = _find_true_color_operations(sensor, name="true_color_crefl")

    assert cira_stretch not in [operation["method"] for operation in operations]


def test_polar_true_color_keeps_full_reflectance_output():
    """Test that the polar and geostationary true colors agree on 100% reflectance."""
    polar = get_enhanced_image(_create_true_color("viirs")).data.values[..., -1]
    geostationary = get_enhanced_image(_create_true_color("fci")).data.values[..., -1]

    np.testing.assert_allclose(polar, geostationary, rtol=1e-6)
