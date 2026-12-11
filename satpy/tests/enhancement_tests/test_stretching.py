"""Unit testing the stretching enhancements functions."""

import dask.array as da
import numpy as np
import pytest
import xarray as xr

from .utils import (
    _get_enhanced_image,
    create_ch1,
    create_ch2,
    create_rgb,
    run_and_check_enhancement,
    run_and_check_enhancement_with_dtype,
)


def _create_reflectances(dtype):
    """Create reflectances in %: invalid, below the floors, at 1%, 3% and 100%."""
    data = np.array([[np.nan, 0.05, 0.5, 1.0, 3.0, 100.0]], dtype=dtype)
    return xr.DataArray(da.from_array(data, chunks=3), dims=("y", "x"), attrs={"test": "test"})


class TestEnhancementsStretching:
    """Class for testing enhancements in satpy.enhancements.contrast module."""

    def setup_method(self):
        """Create test data used by every test."""
        self.ch1 = create_ch1()
        self.ch2 = create_ch2()
        self.rgb = create_rgb()

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_cira_stretch(self, dtype):
        """Test applying the cira_stretch."""
        from satpy.enhancements.contrast import cira_stretch

        expected = np.array([[
            [np.nan, -7.04045974, -7.04045974, 0.79630132, 0.95947296],
            [1.05181359, 1.11651012, 1.16635571, 1.20691137, 1.24110186]]], dtype=dtype)
        run_and_check_enhancement_with_dtype(cira_stretch, self.ch1.astype(dtype), expected)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_cira_stretch_default_floor(self, dtype):
        """Test that the default floor of the cira_stretch is 2.23% reflectance."""
        from satpy.enhancements.contrast import cira_stretch

        expected = np.array([[
            [np.nan, -7.04045974, -7.04045974, 0.79630132, 0.95947296],
            [1.05181359, 1.11651012, 1.16635571, 1.20691137, 1.24110186]]], dtype=dtype)
        run_and_check_enhancement_with_dtype(cira_stretch, self.ch1.astype(dtype), expected, floor=0.0223)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_cira_stretch_floor(self, dtype):
        """Test applying the cira_stretch with a custom floor."""
        from satpy.enhancements.contrast import cira_stretch

        expected = np.array([[[np.nan, -0.54025942, -0.12500426, 0., 0.19812706, 0.83051032]]], dtype=dtype)
        run_and_check_enhancement_with_dtype(cira_stretch, _create_reflectances(dtype), expected, floor=0.01)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_cira_stretch_floor_keeps_the_output_of_full_reflectance(self, dtype):
        """Test that changing the floor does not change the output for 100% reflectance."""
        from satpy.enhancements.contrast import cira_stretch

        default = _get_enhanced_image(cira_stretch, _create_reflectances(dtype)).data.compute()
        lowered = _get_enhanced_image(cira_stretch, _create_reflectances(dtype), floor=0.01).data.compute()

        np.testing.assert_allclose(lowered[0, 0, -1], default[0, 0, -1], rtol=1e-6)
        np.testing.assert_allclose(default[0, 0, -1], 0.83051032, rtol=1e-6)

    def test_cira_stretch_floor_is_monotonic(self):
        """Test that the cira_stretch with a custom floor is increasing with reflectance."""
        from satpy.enhancements.contrast import cira_stretch

        data = xr.DataArray(da.linspace(0.1, 120, 500, chunks=100).reshape((1, 500)), dims=("y", "x"))
        res = _get_enhanced_image(cira_stretch, data, floor=0.01).data.compute()

        assert (np.diff(res[0, 0]) > 0).all()

    def test_cira_stretch_floor_brightens_dark_surfaces(self):
        """Test that lowering the floor brightens the reflectances between the two floors."""
        from satpy.enhancements.contrast import cira_stretch

        default = _get_enhanced_image(cira_stretch, _create_reflectances(np.float64)).data.compute()
        lowered = _get_enhanced_image(cira_stretch, _create_reflectances(np.float64), floor=0.01).data.compute()

        np.testing.assert_allclose(default[0, 0, 4], 0.06477, atol=1e-5)
        np.testing.assert_allclose(lowered[0, 0, 4], 0.19813, atol=1e-5)

    @pytest.mark.parametrize("floor", [0, -0.01, 1, 2.23])
    def test_cira_stretch_invalid_floor(self, floor):
        """Test that the cira_stretch refuses floors that are not reflectance fractions."""
        from satpy.enhancements.contrast import cira_stretch

        with pytest.raises(ValueError, match="floor"):
            _get_enhanced_image(cira_stretch, _create_reflectances(np.float64), floor=floor)

    def test_reinhard(self):
        """Test the reinhard algorithm."""
        from satpy.enhancements.contrast import reinhard_to_srgb
        expected = np.array([[[np.nan, 0., 0., 0.93333793, 1.29432402],
                              [1.55428709, 1.76572249, 1.94738635, 2.10848544, 2.25432809]],

                             [[np.nan, 0., 0., 0.93333793, 1.29432402],
                              [1.55428709, 1.76572249, 1.94738635, 2.10848544, 2.25432809]],

                             [[np.nan, 0., 0., 0.93333793, 1.29432402],
                              [1.55428709, 1.76572249, 1.94738635, 2.10848544, 2.25432809]]])
        run_and_check_enhancement(reinhard_to_srgb, self.rgb, expected)

    def test_piecewise_linear_stretch(self):
        """Test the piecewise_linear_stretch enhancement function."""
        from satpy.enhancements.contrast import piecewise_linear_stretch
        expected = np.array([[
            [np.nan, 0., 0., 0.44378, 0.631734],
            [0.737562, 0.825041, 0.912521, 1., 1.]]])
        run_and_check_enhancement(piecewise_linear_stretch,
                                  self.ch2 / 100.0,
                                  expected,
                                  xp=[0., 25., 55., 100., 255.],
                                  fp=[0., 90., 140., 175., 255.],
                                  reference_scale_factor=255,
                                  )

    def test_btemp_threshold(self):
        """Test applying the cira_stretch."""
        from satpy.enhancements.contrast import btemp_threshold

        expected = np.array([[
            [np.nan, 0.946207, 0.892695, 0.839184, 0.785672],
            [0.73216, 0.595869, 0.158745, -0.278379, -0.715503]]])
        run_and_check_enhancement(btemp_threshold, self.ch1, expected,
                                  min_in=-200, max_in=500, threshold=350)

    def tearDown(self):
        """Clean up."""
