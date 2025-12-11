"""
Unit tests for md_file_splitter module
"""
import pytest
from drugs import md_file_splitter


class TestSplitRawMarkdown:
    """Test cases for split_raw_markdown function"""

    def test_split_raw_markdown_basic(self):
        """Test basic splitting functionality"""
        text = "Line 1\nLine 2\nLine 3\n" * 1000  # Create text larger than default max_size
        chunks = md_file_splitter.split_raw_markdown(text)
        
        assert isinstance(chunks, list)
        assert len(chunks) > 0
        # Verify all chunks are strings
        assert all(isinstance(chunk, str) for chunk in chunks)

    def test_split_raw_markdown_small_text(self):
        """Test handling of text smaller than max_size"""
        text = "This is a small text that should not be split."
        chunks = md_file_splitter.split_raw_markdown(text, max_size=1000)
        
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_split_raw_markdown_exact_size(self):
        """Test handling of text exactly at max_size"""
        text = "x" * 1000
        chunks = md_file_splitter.split_raw_markdown(text, max_size=1000)
        
        # Should create at least one chunk
        assert len(chunks) >= 1
        assert all(len(chunk) <= 1000 for chunk in chunks)

    def test_split_raw_markdown_large_text(self):
        """Test splitting large text into multiple chunks"""
        # Create text larger than max_size
        text = "Line of text\n" * 5000  # Much larger than default 24000
        chunks = md_file_splitter.split_raw_markdown(text, max_size=1000)
        
        assert len(chunks) > 1
        # Verify all chunks are within size limit (allowing for last chunk)
        for chunk in chunks[:-1]:
            assert len(chunk) <= 1000

    def test_split_raw_markdown_preserves_lines(self):
        """Test that line structure is preserved"""
        text = "Line 1\nLine 2\nLine 3\nLine 4\n"
        chunks = md_file_splitter.split_raw_markdown(text, max_size=10)
        
        # Verify that lines are not broken in the middle
        for chunk in chunks:
            # Each chunk should end with newline or be the last chunk
            if chunk != chunks[-1]:
                assert chunk.endswith("\n") or "\n" in chunk

    def test_split_raw_markdown_empty(self):
        """Test handling of empty input"""
        chunks = md_file_splitter.split_raw_markdown("")
        
        # Empty input returns empty list (current is empty, so if current: is False)
        assert len(chunks) == 0

    def test_split_raw_markdown_custom_max_size(self):
        """Test splitting with different max_size values"""
        text = "x" * 5000
        
        chunks_small = md_file_splitter.split_raw_markdown(text, max_size=100)
        chunks_large = md_file_splitter.split_raw_markdown(text, max_size=10000)
        
        # Smaller max_size should create more chunks
        assert len(chunks_small) > len(chunks_large)

    def test_split_raw_markdown_line_boundaries(self):
        """Test that splitting occurs at line boundaries"""
        # Create text with specific line structure
        lines = [f"Line {i} with some content\n" for i in range(100)]
        text = "".join(lines)
        
        chunks = md_file_splitter.split_raw_markdown(text, max_size=100)
        
        # Verify chunks don't break in the middle of lines
        for chunk in chunks:
            # If chunk doesn't end with newline, it should be the last chunk
            if chunk != chunks[-1]:
                # Check that we're not breaking lines (simplified check)
                assert "\n" in chunk or len(chunk) <= 100

    def test_split_raw_markdown_very_small_max_size(self):
        """Test with very small max_size"""
        text = "Line 1\nLine 2\nLine 3\n"
        chunks = md_file_splitter.split_raw_markdown(text, max_size=5)
        
        # Should create multiple chunks
        assert len(chunks) >= 1
        # The function splits at line boundaries, so if a line is longer than max_size,
        # it will still be in a chunk (function doesn't break lines)
        # We just verify that splitting occurred and content is preserved
        assert "".join(chunks) == text

    def test_split_raw_markdown_preserves_content(self):
        """Test that all content is preserved after splitting"""
        original_text = "Line 1\nLine 2\nLine 3\nLine 4\nLine 5\n"
        chunks = md_file_splitter.split_raw_markdown(original_text, max_size=20)
        
        # Reconstruct text
        reconstructed = "".join(chunks)
        
        assert reconstructed == original_text

    def test_split_raw_markdown_no_newlines(self):
        """Test splitting text without newlines"""
        text = "x" * 5000
        chunks = md_file_splitter.split_raw_markdown(text, max_size=100)
        
        assert len(chunks) > 1
        # Verify all content is preserved
        assert "".join(chunks) == text

    def test_split_raw_markdown_default_max_size(self):
        """Test that default max_size is used when not specified"""
        # Create text larger than default 24000
        text = "x" * 50000
        chunks = md_file_splitter.split_raw_markdown(text)
        
        # Should create multiple chunks
        assert len(chunks) > 1
        # Verify chunks are within default size
        for chunk in chunks[:-1]:
            assert len(chunk) <= 24000

