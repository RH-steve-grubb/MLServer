"""Shared preparation checks and worker synchronization for test suites."""

import pytest

pytest.register_assert_rewrite("tests_support.preparation")
