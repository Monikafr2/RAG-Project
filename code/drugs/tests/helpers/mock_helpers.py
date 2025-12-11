"""
Helper functions for creating mocks
"""
from unittest.mock import Mock, AsyncMock


def create_async_context_manager(return_value):
    """
    Create an async context manager mock
    
    Args:
        return_value: The value to return when entering the context
    
    Returns:
        Mock configured as async context manager
    """
    context = AsyncMock()
    context.__aenter__ = AsyncMock(return_value=return_value)
    context.__aexit__ = AsyncMock(return_value=None)
    return context


def create_aiohttp_session_mock(post_responses):
    """
    Create a mock aiohttp.ClientSession that works as an async context manager
    
    Args:
        post_responses: List of response mocks or single response mock
                      Each response should have .status, .json(), .text()
    
    Returns:
        Mock configured as async context manager for ClientSession
    """
    if not isinstance(post_responses, list):
        post_responses = [post_responses]
    
    session_instance = Mock()
    call_count = [0]  # Use list to allow modification in nested function
    
    def mock_post(url, headers, json, timeout):
        # Return the next response, cycling if needed
        response = post_responses[call_count[0] % len(post_responses)]
        call_count[0] += 1
        return create_async_context_manager(response)
    
    session_instance.post = Mock(side_effect=mock_post)
    
    # Make session_instance itself an async context manager
    return create_async_context_manager(session_instance)

