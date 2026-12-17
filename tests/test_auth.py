"""
Unit tests for MAAP authentication and its GDAL wiring.
GDAL is mocked: the tests check which options are set, not network access.
"""
from __future__ import annotations

from unittest.mock import MagicMock, call, patch

import pytest

from biomass_gateway.maap import auth as auth_module
from biomass_gateway.maap.auth import (
    MAAP_DATA_VSI_PREFIX,
    MAAP_GDAL_NETWORK_OPTIONS,
    SETTINGS_TOKEN_KEY,
    MAAPAuthManager,
    apply_gdal_auth,
    configure_gdal_network,
)


@pytest.fixture
def gdal_mock():
    """Replace the gdal module used by auth.py with a fresh mock."""
    mock = MagicMock()
    with patch.object(auth_module, "gdal", mock):
        yield mock


def _header_calls(gdal_mock: MagicMock) -> list:
    return [c for c in gdal_mock.SetPathSpecificOption.call_args_list if c.args[1] == "GDAL_HTTP_HEADERS"]


def _manager_with_offline_token(token: str = "offline-abc") -> MAAPAuthManager:
    manager = MAAPAuthManager()
    manager.settings.setValue(SETTINGS_TOKEN_KEY, token)
    return manager


class TestGdalHelpers:

    def test_apply_gdal_auth_sets_path_specific_header(self, gdal_mock: MagicMock) -> None:
        apply_gdal_auth("tok-1")

        gdal_mock.SetPathSpecificOption.assert_called_once_with(
            MAAP_DATA_VSI_PREFIX, "GDAL_HTTP_HEADERS", "Authorization: Bearer tok-1"
        )
        gdal_mock.SetConfigOption.assert_not_called()
        gdal_mock.SetThreadLocalConfigOption.assert_not_called()
        gdal_mock.VSICurlPartialClearCache.assert_called_once_with(MAAP_DATA_VSI_PREFIX)

    def test_apply_gdal_auth_none_unsets_header(self, gdal_mock: MagicMock) -> None:
        apply_gdal_auth(None)

        gdal_mock.SetPathSpecificOption.assert_called_once_with(MAAP_DATA_VSI_PREFIX, "GDAL_HTTP_HEADERS", None)
        gdal_mock.VSICurlPartialClearCache.assert_called_once_with(MAAP_DATA_VSI_PREFIX)

    def test_header_scoped_to_maap_data_host(self) -> None:
        assert MAAP_DATA_VSI_PREFIX == "/vsicurl/https://catalog.maap.eo.esa.int/data/"

    def test_fallback_to_global_option_on_old_gdal(self) -> None:
        old_gdal = MagicMock(spec=["SetConfigOption", "VSICurlPartialClearCache", "__version__"])
        with patch.object(auth_module, "gdal", old_gdal):
            apply_gdal_auth("tok-1")

        old_gdal.SetConfigOption.assert_called_once_with("GDAL_HTTP_HEADERS", "Authorization: Bearer tok-1")

    def test_configure_gdal_network_sets_all_options_path_specific(self, gdal_mock: MagicMock) -> None:
        configure_gdal_network()

        expected = [call(MAAP_DATA_VSI_PREFIX, key, value) for key, value in MAAP_GDAL_NETWORK_OPTIONS.items()]
        assert gdal_mock.SetPathSpecificOption.call_args_list == expected
        gdal_mock.SetConfigOption.assert_not_called()


class TestManagerKeepsGdalInSync:

    def test_refresh_sets_header(self, gdal_mock: MagicMock) -> None:
        manager = _manager_with_offline_token()
        with patch.object(manager, "_exchange_token", return_value=("access-1", 36000, "user")):
            assert manager.get_access_token() == "access-1"

        assert _header_calls(gdal_mock)[-1] == call(
            MAAP_DATA_VSI_PREFIX, "GDAL_HTTP_HEADERS", "Authorization: Bearer access-1"
        )

    def test_cached_token_does_not_touch_gdal(self, gdal_mock: MagicMock) -> None:
        manager = _manager_with_offline_token()
        with patch.object(manager, "_exchange_token", return_value=("access-1", 36000, "user")) as exchange:
            manager.get_access_token()
            gdal_mock.reset_mock()
            manager.get_access_token()

        exchange.assert_called_once()
        gdal_mock.SetPathSpecificOption.assert_not_called()
        gdal_mock.VSICurlPartialClearCache.assert_not_called()

    def test_early_refresh_within_margin(self, gdal_mock: MagicMock) -> None:
        manager = _manager_with_offline_token()
        # token valid for 4 more minutes: fine for the default margin, refreshed with a 5 min margin
        with patch.object(manager, "_exchange_token", side_effect=[("access-1", 240, "u"), ("access-2", 36000, "u")]):
            manager.get_access_token()
            assert manager.get_access_token() == "access-1"
            assert manager.get_access_token(min_validity_s=300) == "access-2"

        assert _header_calls(gdal_mock)[-1].args[2] == "Authorization: Bearer access-2"

    def test_validate_token_sets_header(self, gdal_mock: MagicMock) -> None:
        manager = MAAPAuthManager()
        with patch.object(manager, "_exchange_token", return_value=("access-v", 36000, "user")):
            result = manager.validate_token("offline-xyz")

        assert result.is_valid
        assert _header_calls(gdal_mock)[-1].args[2] == "Authorization: Bearer access-v"

    def test_clear_token_unsets_header(self, gdal_mock: MagicMock) -> None:
        manager = _manager_with_offline_token()
        with patch.object(manager, "_exchange_token", return_value=("access-1", 36000, "user")):
            manager.get_access_token()
        manager.clear_token()

        assert _header_calls(gdal_mock)[-1] == call(MAAP_DATA_VSI_PREFIX, "GDAL_HTTP_HEADERS", None)
        assert manager.get_offline_token() is None

    def test_no_offline_token_leaves_gdal_untouched(self, gdal_mock: MagicMock) -> None:
        manager = MAAPAuthManager()
        assert manager.get_access_token() is None
        gdal_mock.SetPathSpecificOption.assert_not_called()
