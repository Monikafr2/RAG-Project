"""
Prompts and prompts templates support
"""

import re
import os
import yaml


class Prompt:
    """
    Filled prompt with model configuration
    """
    def __init__(self, name: str, prompt: str, model_name: str, model_params: dict):
        """Initialize Prompt class

        Args:
            name (str): template name
            prompt (str): filled prompt text
            model_name (str): model name
            model_params (dict): model params
        """
        self.name = name
        self.prompt = prompt
        self.model_name = model_name
        self.model_params = model_params


class PromptTemplate:
    def __init__(self, template: str, name: str, model_name: str, model_params: dict):
        """Prompt template

        Args:
            template (str): template string
            name (str): template name
        """
        self.name = name
        self.template = template
        self.fields_names = self._extract_fields_names(template)
        self.model_name = model_name
        self.model_params = model_params

    @staticmethod
    def _extract_fields_names(template: str) -> list[str]:
        """Returns all fields names from string
        Fields format '{field_name}'
        
        Args:
            template (str): template string

        Returns:
            (list[str]): list with fields names
        """
        return re.findall("\\{([_A-Za-z][A-Z_a-z0-9]*)\\}", template)

    def _check_fields(self, **fields):
        """Check if fields are missing

        Args:
            **fields

        Raises:
            ValueError - if fields are missing
        """
        missing_fields = [
            field_name
            for field_name in self.fields_names
            if field_name not in fields.keys()
        ]
        if missing_fields:
            raise ValueError(f"[ ERROR ] Missing field {missing_fields} for prompt {self.name}")

    def fill(self, **fields) -> Prompt:
        """Fill prompt

        Args:
            **fields

        Returns:
            list[dict[str, str]]: filled prompt
        """
        self._check_fields(**fields)
        filled = self.template.format(**fields)

        return Prompt(
            name = self.name,
            prompt = filled, 
            model_name = self.model_name,
            model_params = self.model_params
        )

    def __len__(self) -> int:
        return 1
    
    @classmethod
    def template_from_file(cls, template_path: str, name: str) -> "PromptTemplate":
        """Load template from file

        Args:
            template_path (str): path to file with templates
            name (str): template name

        Returns:
            (PromptTemplate) : loaded template

        Raises:
            FileNotFound - if template file not found
            ValueError - if template is not found in file
        """
        # check if file exists
        if not os.path.exists(template_path):
            raise FileNotFoundError(f"[ ERROR ] Template file {template_path} not found.")
        # load template from file as yaml
        with open(template_path, "r", encoding="utf-8") as f:
            template = yaml.load(f, Loader = yaml.SafeLoader)

        if name not in template:
            raise ValueError(f"[ ERROR ] Template {name} not found in {template_path}.")

        # return template
        return cls(template[name]["prompt"], name, template[name]["model"], template[name]["model_params"])

    

