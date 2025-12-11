"""
Unit tests for question_answer_module
"""
import pytest
from unittest.mock import Mock, patch, AsyncMock, MagicMock


class TestValidateQuestion:
    """Test cases for validate_question function"""

    @pytest.mark.asyncio
    @patch('drugs.question_answer_module.openrouter.OpenRouter')
    @patch('drugs.question_answer_module.prompts.PromptTemplate')
    async def test_validate_question_valid(
        self, mock_template_class, mock_openrouter_class, mock_openrouter_api_key
    ):
        """Test validation of valid question"""
        from drugs import question_answer_module
        
        # Mock PromptTemplate
        mock_template = Mock()
        mock_template.fill.return_value = Mock(
            prompt="Test prompt",
            model_name="test-model",
            model_params={}
        )
        mock_template_class.template_from_file.return_value = mock_template
        
        # Mock OpenRouter
        mock_openrouter = Mock()
        mock_openrouter.send = AsyncMock(return_value={
            "text": "VALID"
        })
        mock_openrouter_class.return_value = mock_openrouter
        
        result = await question_answer_module.validate_question("What is a drug?")
        
        assert result == "VALID"
        mock_openrouter.send.assert_called_once()

    @pytest.mark.asyncio
    @patch('drugs.question_answer_module.openrouter.OpenRouter')
    @patch('drugs.question_answer_module.prompts.PromptTemplate')
    async def test_validate_question_invalid(
        self, mock_template_class, mock_openrouter_class, mock_openrouter_api_key
    ):
        """Test validation of invalid question"""
        from drugs import question_answer_module
        
        mock_template = Mock()
        mock_template.fill.return_value = Mock(
            prompt="Test", model_name="test", model_params={}
        )
        mock_template_class.template_from_file.return_value = mock_template
        
        mock_openrouter = Mock()
        mock_openrouter.send = AsyncMock(return_value={
            "text": "INVALID"
        })
        mock_openrouter_class.return_value = mock_openrouter
        
        result = await question_answer_module.validate_question("???")
        
        assert result == "INVALID"

    @pytest.mark.asyncio
    @patch('drugs.question_answer_module.openrouter.OpenRouter')
    @patch('drugs.question_answer_module.prompts.PromptTemplate')
    async def test_validate_question_empty(
        self, mock_template_class, mock_openrouter_class, mock_openrouter_api_key
    ):
        """Test handling of empty question"""
        from drugs import question_answer_module
        
        mock_template = Mock()
        mock_template.fill.return_value = Mock(
            prompt="Test", model_name="test", model_params={}
        )
        mock_template_class.template_from_file.return_value = mock_template
        
        mock_openrouter = Mock()
        mock_openrouter.send = AsyncMock(return_value={
            "text": "INVALID"
        })
        mock_openrouter_class.return_value = mock_openrouter
        
        result = await question_answer_module.validate_question("")
        
        assert isinstance(result, str)

    @pytest.mark.asyncio
    @patch('drugs.question_answer_module.openrouter.OpenRouter')
    @patch('drugs.question_answer_module.prompts.PromptTemplate')
    async def test_validate_question_api_error(
        self, mock_template_class, mock_openrouter_class, mock_openrouter_api_key
    ):
        """Test handling of API errors"""
        from drugs import question_answer_module
        
        mock_template = Mock()
        mock_template.fill.return_value = Mock(
            prompt="Test", model_name="test", model_params={}
        )
        mock_template_class.template_from_file.return_value = mock_template
        
        mock_openrouter = Mock()
        mock_openrouter.send = AsyncMock(side_effect=Exception("API error"))
        mock_openrouter_class.return_value = mock_openrouter
        
        with pytest.raises(Exception):
            await question_answer_module.validate_question("Test question")

    @pytest.mark.asyncio
    @patch('drugs.question_answer_module.openrouter.OpenRouter')
    @patch('drugs.question_answer_module.prompts.PromptTemplate')
    async def test_validate_question_response_format(
        self, mock_template_class, mock_openrouter_class, mock_openrouter_api_key
    ):
        """Test response format handling"""
        from drugs import question_answer_module
        
        mock_template = Mock()
        mock_template.fill.return_value = Mock(
            prompt="Test", model_name="test", model_params={}
        )
        mock_template_class.template_from_file.return_value = mock_template
        
        mock_openrouter = Mock()
        mock_openrouter.send = AsyncMock(return_value={
            "text": "  valid  "  # With whitespace
        })
        mock_openrouter_class.return_value = mock_openrouter
        
        result = await question_answer_module.validate_question("Test")
        
        # Should be stripped and uppercased
        assert result == "VALID"


class TestValidateAnswer:
    """Test cases for validate_answer function"""

    @pytest.mark.asyncio
    @patch('drugs.question_answer_module.openrouter.OpenRouter')
    @patch('drugs.question_answer_module.prompts.PromptTemplate')
    async def test_validate_answer_valid(
        self, mock_template_class, mock_openrouter_class, mock_openrouter_api_key, capsys
    ):
        """Test validation of correct answer"""
        from drugs import question_answer_module
        
        mock_template = Mock()
        mock_template.fill.return_value = Mock(
            prompt="Test", model_name="test", model_params={}
        )
        mock_template_class.template_from_file.return_value = mock_template
        
        mock_openrouter = Mock()
        mock_openrouter.send = AsyncMock(return_value={
            "text": "SUPPORTED"
        })
        mock_openrouter_class.return_value = mock_openrouter
        
        result = await question_answer_module.validate_answer(
            "Question?", "Answer", "Context"
        )
        
        assert result is True
        output = capsys.readouterr()
        assert "VALID" in output.out

    @pytest.mark.asyncio
    @patch('drugs.question_answer_module.openrouter.OpenRouter')
    @patch('drugs.question_answer_module.prompts.PromptTemplate')
    async def test_validate_answer_invalid(
        self, mock_template_class, mock_openrouter_class, mock_openrouter_api_key, capsys
    ):
        """Test validation of incorrect answer"""
        from drugs import question_answer_module
        
        mock_template = Mock()
        mock_template.fill.return_value = Mock(
            prompt="Test", model_name="test", model_params={}
        )
        mock_template_class.template_from_file.return_value = mock_template
        
        mock_openrouter = Mock()
        mock_openrouter.send = AsyncMock(return_value={
            "text": "UNSUPPORTED"
        })
        mock_openrouter_class.return_value = mock_openrouter
        
        result = await question_answer_module.validate_answer(
            "Question?", "Answer", "Context"
        )
        
        assert result is False
        output = capsys.readouterr()
        assert "INVALID" in output.out

    @pytest.mark.asyncio
    @patch('drugs.question_answer_module.openrouter.OpenRouter')
    @patch('drugs.question_answer_module.prompts.PromptTemplate')
    async def test_validate_answer_missing_context(
        self, mock_template_class, mock_openrouter_class, mock_openrouter_api_key
    ):
        """Test handling of missing context"""
        from drugs import question_answer_module
        
        mock_template = Mock()
        mock_template.fill.return_value = Mock(
            prompt="Test", model_name="test", model_params={}
        )
        mock_template_class.template_from_file.return_value = mock_template
        
        mock_openrouter = Mock()
        mock_openrouter.send = AsyncMock(return_value={
            "text": "UNSUPPORTED"
        })
        mock_openrouter_class.return_value = mock_openrouter
        
        result = await question_answer_module.validate_answer(
            "Question?", "Answer", ""
        )
        
        assert result is False

    @pytest.mark.asyncio
    @patch('drugs.question_answer_module.openrouter.OpenRouter')
    @patch('drugs.question_answer_module.prompts.PromptTemplate')
    async def test_validate_answer_api_error(
        self, mock_template_class, mock_openrouter_class, mock_openrouter_api_key
    ):
        """Test handling of API errors"""
        from drugs import question_answer_module
        
        mock_template = Mock()
        mock_template.fill.return_value = Mock(
            prompt="Test", model_name="test", model_params={}
        )
        mock_template_class.template_from_file.return_value = mock_template
        
        mock_openrouter = Mock()
        mock_openrouter.send = AsyncMock(side_effect=Exception("API error"))
        mock_openrouter_class.return_value = mock_openrouter
        
        with pytest.raises(Exception):
            await question_answer_module.validate_answer(
                "Question?", "Answer", "Context"
            )

    @pytest.mark.asyncio
    @patch('drugs.question_answer_module.openrouter.OpenRouter')
    @patch('drugs.question_answer_module.prompts.PromptTemplate')
    async def test_validate_answer_invalid_judgment(
        self, mock_template_class, mock_openrouter_class, mock_openrouter_api_key, capsys
    ):
        """Test handling of invalid judgment response"""
        from drugs import question_answer_module
        
        mock_template = Mock()
        mock_template.fill.return_value = Mock(
            prompt="Test", model_name="test", model_params={}
        )
        mock_template_class.template_from_file.return_value = mock_template
        
        mock_openrouter = Mock()
        mock_openrouter.send = AsyncMock(return_value={
            "text": "INVALID JUDGMENT"  # Neither SUPPORTED nor UNSUPPORTED
        })
        mock_openrouter_class.return_value = mock_openrouter
        
        result = await question_answer_module.validate_answer(
            "Question?", "Answer", "Context"
        )
        
        assert result is False
        output = capsys.readouterr()
        assert "INVALID judgment" in output.out


class TestAnswerAndValidate:
    """Test cases for answer_and_validate function"""

    @pytest.mark.asyncio
    @patch('drugs.question_answer_module.validate_answer')
    @patch('drugs.question_answer_module.openrouter.OpenRouter')
    @patch('drugs.question_answer_module.prompts.PromptTemplate')
    @patch('drugs.question_answer_module.chromadbrouter.ChromaOpenRouterEmbedder')
    async def test_answer_and_validate_success(
        self, mock_embedder_class, mock_template_class, mock_openrouter_class,
        mock_validate_answer, mock_openrouter_api_key
    ):
        """Test complete Q&A workflow"""
        from drugs import question_answer_module
        
        # Mock ChromaOpenRouterEmbedder
        mock_embedder = Mock()
        mock_embedder.query = AsyncMock(return_value={
            "documents": ["Document 1", "Document 2"],
            "metadatas": [
                {"article_title": "Article 1", "section": "Intro"},
                {"article_title": "Article 2", "section": "Methods"}
            ],
            "distances": [0.1, 0.2]
        })
        mock_embedder.get_cost_summary.return_value = {"total": 0.001}
        mock_embedder_class.return_value = mock_embedder
        
        # Mock PromptTemplate for answer
        mock_answer_template = Mock()
        mock_answer_template.fill.return_value = Mock(
            prompt="Answer prompt", model_name="test", model_params={}
        )
        mock_template_class.template_from_file.return_value = mock_answer_template
        
        # Mock OpenRouter
        mock_openrouter = Mock()
        mock_openrouter.send = AsyncMock(return_value={
            "text": "This is the answer"
        })
        mock_openrouter_class.return_value = mock_openrouter
        
        # Mock validate_answer
        mock_validate_answer.return_value = True
        
        result = await question_answer_module.answer_and_validate(
            "What is a drug?"
        )
        
        assert result["answer"] == "This is the answer"
        assert result["is_valid"] is True
        assert result["cost"] == 0.001
        assert result["context"] is not None

    @pytest.mark.asyncio
    @patch('drugs.question_answer_module.chromadbrouter.ChromaOpenRouterEmbedder')
    async def test_answer_and_validate_no_results(
        self, mock_embedder_class, mock_openrouter_api_key
    ):
        """Test handling of no search results"""
        from drugs import question_answer_module
        
        # Mock ChromaOpenRouterEmbedder with no results
        mock_embedder = Mock()
        mock_embedder.query = AsyncMock(return_value={
            "documents": [],
            "metadatas": [],
            "distances": []
        })
        mock_embedder_class.return_value = mock_embedder
        
        result = await question_answer_module.answer_and_validate(
            "What is a drug?"
        )
        
        assert result["answer"] is None
        assert result["is_valid"] is None
        assert result["cost"] is None
        assert result["context"] is None

    @pytest.mark.asyncio
    @patch('drugs.question_answer_module.validate_answer')
    @patch('drugs.question_answer_module.openrouter.OpenRouter')
    @patch('drugs.question_answer_module.prompts.PromptTemplate')
    @patch('drugs.question_answer_module.chromadbrouter.ChromaOpenRouterEmbedder')
    async def test_answer_and_validate_show_context(
        self, mock_embedder_class, mock_template_class, mock_openrouter_class,
        mock_validate_answer, mock_openrouter_api_key
    ):
        """Test show_context parameter"""
        from drugs import question_answer_module
        
        mock_embedder = Mock()
        mock_embedder.query = AsyncMock(return_value={
            "documents": ["Document 1"],
            "metadatas": [{"article_title": "Article 1"}],
            "distances": [0.1]
        })
        mock_embedder.get_cost_summary.return_value = {"total": 0.001}
        mock_embedder_class.return_value = mock_embedder
        
        mock_template = Mock()
        mock_template.fill.return_value = Mock(
            prompt="Test", model_name="test", model_params={}
        )
        mock_template_class.template_from_file.return_value = mock_template
        
        mock_openrouter = Mock()
        mock_openrouter.send = AsyncMock(return_value={
            "text": "Answer"
        })
        mock_openrouter_class.return_value = mock_openrouter
        
        mock_validate_answer.return_value = True
        
        result = await question_answer_module.answer_and_validate(
            "Question?", show_context=True
        )
        
        assert result["context"] is not None
        assert len(result["context"]) > 0

    @pytest.mark.asyncio
    @patch('drugs.question_answer_module.validate_answer')
    @patch('drugs.question_answer_module.openrouter.OpenRouter')
    @patch('drugs.question_answer_module.prompts.PromptTemplate')
    @patch('drugs.question_answer_module.chromadbrouter.ChromaOpenRouterEmbedder')
    async def test_answer_and_validate_cost_tracking(
        self, mock_embedder_class, mock_template_class, mock_openrouter_class,
        mock_validate_answer, mock_openrouter_api_key
    ):
        """Test cost tracking"""
        from drugs import question_answer_module
        
        mock_embedder = Mock()
        mock_embedder.query = AsyncMock(return_value={
            "documents": ["Document 1"],
            "metadatas": [{"article_title": "Article 1"}],
            "distances": [0.1]
        })
        mock_embedder.get_cost_summary.return_value = {"total": 0.005}
        mock_embedder_class.return_value = mock_embedder
        
        mock_template = Mock()
        mock_template.fill.return_value = Mock(
            prompt="Test", model_name="test", model_params={}
        )
        mock_template_class.template_from_file.return_value = mock_template
        
        mock_openrouter = Mock()
        mock_openrouter.send = AsyncMock(return_value={
            "text": "Answer"
        })
        mock_openrouter_class.return_value = mock_openrouter
        
        mock_validate_answer.return_value = True
        
        result = await question_answer_module.answer_and_validate("Question?")
        
        assert result["cost"] == 0.005

    @pytest.mark.asyncio
    @patch('drugs.question_answer_module.validate_answer')
    @patch('drugs.question_answer_module.openrouter.OpenRouter')
    @patch('drugs.question_answer_module.prompts.PromptTemplate')
    @patch('drugs.question_answer_module.chromadbrouter.ChromaOpenRouterEmbedder')
    async def test_answer_and_validate_persist_directory(
        self, mock_embedder_class, mock_template_class, mock_openrouter_class,
        mock_validate_answer, mock_openrouter_api_key
    ):
        """Test custom persist directory"""
        from drugs import question_answer_module
        
        mock_embedder = Mock()
        mock_embedder.query = AsyncMock(return_value={
            "documents": ["Document 1"],
            "metadatas": [{"article_title": "Article 1"}],
            "distances": [0.1]
        })
        mock_embedder.get_cost_summary.return_value = {"total": 0.001}
        mock_embedder_class.return_value = mock_embedder
        
        mock_template = Mock()
        mock_template.fill.return_value = Mock(
            prompt="Test", model_name="test", model_params={}
        )
        mock_template_class.template_from_file.return_value = mock_template
        
        mock_openrouter = Mock()
        mock_openrouter.send = AsyncMock(return_value={
            "text": "Answer"
        })
        mock_openrouter_class.return_value = mock_openrouter
        
        mock_validate_answer.return_value = True
        
        await question_answer_module.answer_and_validate(
            "Question?", persist_directory="/custom/path"
        )
        
        # Verify embedder was created with custom persist_directory
        mock_embedder_class.assert_called_once()
        call_kwargs = mock_embedder_class.call_args[1]
        assert call_kwargs["persist_directory"] == "/custom/path"

    @pytest.mark.asyncio
    @patch('drugs.question_answer_module.validate_answer')
    @patch('drugs.question_answer_module.openrouter.OpenRouter')
    @patch('drugs.question_answer_module.prompts.PromptTemplate')
    @patch('drugs.question_answer_module.chromadbrouter.ChromaOpenRouterEmbedder')
    async def test_answer_and_validate_collection_name(
        self, mock_embedder_class, mock_template_class, mock_openrouter_class,
        mock_validate_answer, mock_openrouter_api_key
    ):
        """Test custom collection name"""
        from drugs import question_answer_module
        
        mock_embedder = Mock()
        mock_embedder.query = AsyncMock(return_value={
            "documents": ["Document 1"],
            "metadatas": [{"article_title": "Article 1"}],
            "distances": [0.1]
        })
        mock_embedder.get_cost_summary.return_value = {"total": 0.001}
        mock_embedder_class.return_value = mock_embedder
        
        mock_template = Mock()
        mock_template.fill.return_value = Mock(
            prompt="Test", model_name="test", model_params={}
        )
        mock_template_class.template_from_file.return_value = mock_template
        
        mock_openrouter = Mock()
        mock_openrouter.send = AsyncMock(return_value={
            "text": "Answer"
        })
        mock_openrouter_class.return_value = mock_openrouter
        
        mock_validate_answer.return_value = True
        
        await question_answer_module.answer_and_validate(
            "Question?", collection_name="custom_collection"
        )
        
        # Verify embedder was created with custom collection name
        call_kwargs = mock_embedder_class.call_args[1]
        assert call_kwargs["collection_name"] == "custom_collection"

    @pytest.mark.asyncio
    @patch('drugs.question_answer_module.validate_answer')
    @patch('drugs.question_answer_module.openrouter.OpenRouter')
    @patch('drugs.question_answer_module.prompts.PromptTemplate')
    @patch('drugs.question_answer_module.chromadbrouter.ChromaOpenRouterEmbedder')
    async def test_answer_and_validate_metadata_filtering(
        self, mock_embedder_class, mock_template_class, mock_openrouter_class,
        mock_validate_answer, mock_openrouter_api_key
    ):
        """Test metadata filtering in context building"""
        from drugs import question_answer_module
        
        mock_embedder = Mock()
        mock_embedder.query = AsyncMock(return_value={
            "documents": ["Document 1"],
            "metadatas": [{
                "article_title": "Article 1",
                "model_name": "Model 1",
                "disease_name": "Disease 1",
                "section": "Introduction",
                "subsection": "Overview",
                "diseases": "disease1, disease2",
                "drugs": "drug1",
                "methods": "method1",
                "datasets": "dataset1"
            }],
            "distances": [0.1]
        })
        mock_embedder.get_cost_summary.return_value = {"total": 0.001}
        mock_embedder_class.return_value = mock_embedder
        
        mock_template = Mock()
        mock_template.fill.return_value = Mock(
            prompt="Test", model_name="test", model_params={}
        )
        mock_template_class.template_from_file.return_value = mock_template
        
        mock_openrouter = Mock()
        mock_openrouter.send = AsyncMock(return_value={
            "text": "Answer"
        })
        mock_openrouter_class.return_value = mock_openrouter
        
        mock_validate_answer.return_value = True
        
        result = await question_answer_module.answer_and_validate("Question?")
        
        # Verify context includes metadata
        assert "Article 1" in result["context"]
        assert "Model 1" in result["context"]
        assert "Disease 1" in result["context"]

