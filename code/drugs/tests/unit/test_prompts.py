"""
Unit tests for prompts module
"""
import os
import pytest
import tempfile
from unittest.mock import patch, mock_open
from drugs.prompts import Prompt, PromptTemplate


class TestPrompt:
    """Test cases for Prompt class"""

    def test_prompt_init(self):
        """Test Prompt initialization"""
        prompt = Prompt(
            name="test_prompt",
            prompt="This is a test prompt",
            model_name="google/gemini-2.5-flash",
            model_params={"temperature": 0.1}
        )
        
        assert prompt.name == "test_prompt"
        assert prompt.prompt == "This is a test prompt"
        assert prompt.model_name == "google/gemini-2.5-flash"
        assert prompt.model_params == {"temperature": 0.1}

    def test_prompt_attributes(self):
        """Test Prompt attributes"""
        prompt = Prompt(
            name="test",
            prompt="prompt text",
            model_name="model",
            model_params={}
        )
        
        assert hasattr(prompt, "name")
        assert hasattr(prompt, "prompt")
        assert hasattr(prompt, "model_name")
        assert hasattr(prompt, "model_params")


class TestPromptTemplate:
    """Test cases for PromptTemplate class"""

    def test_extract_fields_names_simple(self):
        """Test extracting single field name"""
        template = "Hello {name}!"
        fields = PromptTemplate._extract_fields_names(template)
        
        assert fields == ["name"]

    def test_extract_fields_names_multiple(self):
        """Test extracting multiple field names"""
        template = "Hello {name}, you are {age} years old."
        fields = PromptTemplate._extract_fields_names(template)
        
        assert "name" in fields
        assert "age" in fields
        assert len(fields) == 2

    def test_extract_fields_names_nested(self):
        """Test extracting nested field names"""
        template = "{field1} and {field2} with {field3}"
        fields = PromptTemplate._extract_fields_names(template)
        
        assert len(fields) == 3
        assert "field1" in fields
        assert "field2" in fields
        assert "field3" in fields

    def test_extract_fields_names_no_fields(self):
        """Test template with no fields"""
        template = "No fields here!"
        fields = PromptTemplate._extract_fields_names(template)
        
        assert fields == []

    def test_extract_fields_names_complex(self):
        """Test extracting fields from complex template"""
        template = """
        Document: {document}
        Question: {question}
        Context: {context}
        """
        fields = PromptTemplate._extract_fields_names(template)
        
        assert len(fields) == 3
        assert "document" in fields
        assert "question" in fields
        assert "context" in fields

    def test_check_fields_all_present(self):
        """Test field check when all fields are provided"""
        template = PromptTemplate(
            template="Hello {name}!",
            name="test",
            model_name="model",
            model_params={}
        )
        
        # Should not raise
        template._check_fields(name="John")

    def test_check_fields_missing(self):
        """Test that ValueError is raised for missing fields"""
        template = PromptTemplate(
            template="Hello {name}, age {age}!",
            name="test",
            model_name="model",
            model_params={}
        )
        
        with pytest.raises(ValueError, match="Missing field"):
            template._check_fields(name="John")

    def test_check_fields_extra_fields(self):
        """Test that extra fields are allowed"""
        template = PromptTemplate(
            template="Hello {name}!",
            name="test",
            model_name="model",
            model_params={}
        )
        
        # Should not raise even with extra field
        template._check_fields(name="John", extra="ignored")

    def test_fill_success(self):
        """Test successful template filling"""
        template = PromptTemplate(
            template="Hello {name}, you are {age} years old.",
            name="greeting",
            model_name="google/gemini-2.5-flash",
            model_params={"temperature": 0.1}
        )
        
        prompt = template.fill(name="John", age="25")
        
        assert isinstance(prompt, Prompt)
        assert prompt.name == "greeting"
        assert prompt.prompt == "Hello John, you are 25 years old."
        assert prompt.model_name == "google/gemini-2.5-flash"
        assert prompt.model_params == {"temperature": 0.1}

    def test_fill_with_all_fields(self):
        """Test filling template with all required fields"""
        template = PromptTemplate(
            template="{field1} {field2} {field3}",
            name="test",
            model_name="model",
            model_params={}
        )
        
        prompt = template.fill(field1="A", field2="B", field3="C")
        
        assert prompt.prompt == "A B C"

    def test_fill_preserves_model_config(self):
        """Test that model configuration is preserved when filling"""
        template = PromptTemplate(
            template="Test {value}",
            name="test",
            model_name="custom-model",
            model_params={"temperature": 0.5, "max_tokens": 100}
        )
        
        prompt = template.fill(value="example")
        
        assert prompt.model_name == "custom-model"
        assert prompt.model_params == {"temperature": 0.5, "max_tokens": 100}

    def test_template_from_file_success(self, sample_prompts_yaml):
        """Test loading template from YAML file"""
        template = PromptTemplate.template_from_file(sample_prompts_yaml, "test_template")
        
        assert template.name == "test_template"
        assert "field1" in template.fields_names
        assert "field2" in template.fields_names
        assert template.model_name == "google/gemini-2.5-flash"

    def test_template_from_file_not_found(self):
        """Test that FileNotFoundError is raised for non-existent file"""
        with pytest.raises(FileNotFoundError, match="Template file.*not found"):
            PromptTemplate.template_from_file("non_existent.yaml", "template")

    def test_template_from_file_template_not_found(self, tmp_path):
        """Test that ValueError is raised for missing template in file"""
        yaml_file = tmp_path / "prompts.yaml"
        yaml_content = """
other_template:
  model: test-model
  model_params: {}
  prompt: "Different template"
"""
        yaml_file.write_text(yaml_content, encoding="utf-8")
        
        with pytest.raises(ValueError, match="Template.*not found"):
            PromptTemplate.template_from_file(str(yaml_file), "missing_template")

    def test_template_len(self):
        """Test __len__ method"""
        template = PromptTemplate(
            template="Test template",
            name="test",
            model_name="model",
            model_params={}
        )
        
        assert len(template) == 1

    def test_template_from_file_complex(self, tmp_path):
        """Test loading complex template from file"""
        yaml_content = """
complex_template:
  model: google/gemini-2.5-flash
  model_params:
    temperature: 0.1
    max_tokens: 2000
  prompt: |
    This is a complex prompt with {variable1} and {variable2}.
    
    Additional context: {context}
"""
        yaml_file = tmp_path / "prompts.yaml"
        yaml_file.write_text(yaml_content, encoding="utf-8")
        
        template = PromptTemplate.template_from_file(str(yaml_file), "complex_template")
        
        assert template.model_name == "google/gemini-2.5-flash"
        assert template.model_params["temperature"] == 0.1
        assert template.model_params["max_tokens"] == 2000
        assert "variable1" in template.fields_names
        assert "variable2" in template.fields_names
        assert "context" in template.fields_names

    def test_fill_multiple_uses(self):
        """Test filling template multiple times"""
        template = PromptTemplate(
            template="Hello {name}!",
            name="greeting",
            model_name="model",
            model_params={}
        )
        
        prompt1 = template.fill(name="Alice")
        prompt2 = template.fill(name="Bob")
        
        assert prompt1.prompt == "Hello Alice!"
        assert prompt2.prompt == "Hello Bob!"
        assert prompt1.name == prompt2.name

