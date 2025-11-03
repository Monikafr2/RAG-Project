"""
Unit tests for logo module
"""
import pytest
from io import StringIO
from unittest.mock import patch
from drugs.logo import logo, __logo__


class TestLogo:
    """Test cases for logo function"""

    def test_logo_prints_version(self, capsys):
        """Test that logo prints version"""
        version = "0.0.1"
        logo(version)
        
        captured = capsys.readouterr()
        assert version in captured.out
        assert "v" + version in captured.out

    def test_logo_version_format(self, capsys):
        """Test version formatting"""
        version = "1.2.3"
        logo(version)
        
        captured = capsys.readouterr()
        assert f"v{version}" in captured.out

    def test_logo_output_format(self, capsys):
        """Test that logo output contains the logo art"""
        version = "0.0.1"
        logo(version)
        
        captured = capsys.readouterr()
        # Logo should contain some characters
        assert len(captured.out) > 0
        # Should contain version
        assert "v0.0.1" in captured.out

    def test_logo_different_versions(self, capsys):
        """Test logo with different version strings"""
        versions = ["1.0.0", "2.3.4", "10.20.30"]
        
        for version in versions:
            logo(version)
            captured = capsys.readouterr()
            assert f"v{version}" in captured.out

    def test_logo_long_version(self, capsys):
        """Test logo with long version string"""
        long_version = "1.2.3.4.5-beta-rc1"
        logo(long_version)
        
        captured = capsys.readouterr()
        assert f"v{long_version}" in captured.out

    def test_logo_short_version(self, capsys):
        """Test logo with short version string"""
        short_version = "1"
        logo(short_version)
        
        captured = capsys.readouterr()
        assert f"v{short_version}" in captured.out

    def test_logo_module_logo_constant(self):
        """Test that __logo__ constant exists"""
        assert __logo__ is not None
        assert isinstance(__logo__, str)
        assert len(__logo__) > 0

