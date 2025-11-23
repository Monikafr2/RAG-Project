"""
Setup script for the drugs package
"""
from setuptools import setup, find_packages
import os

# Read version from package __init__.py
def get_version():
    init_path = os.path.join(os.path.dirname(__file__), 'src', 'drugs', '__init__.py')
    with open(init_path, 'r') as f:
        for line in f:
            if line.startswith('__version__'):
                return line.split('=')[1].strip().strip('"').strip("'")
    return '0.0.1'

# Read long description from README if it exists
def get_long_description():
    readme_path = os.path.join(os.path.dirname(__file__), '..', '..', 'README.md')
    if os.path.exists(readme_path):
        with open(readme_path, 'r', encoding='utf-8') as f:
            return f.read()
    return ""

setup(
    name='drugs',
    version=get_version(),
    description='PDF to Markdown converter with ChromaDB and OpenRouter integration',
    long_description=get_long_description(),
    long_description_content_type='text/markdown',
    author='Dorota Danielak, Ewa Militowska, Monika Fajfer-Jakubek, Konrad J. Dębski',
    author_email='',
    url='',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    python_requires='>=3.8',
    install_requires=[
        'PyMuPDF>=1.23.0',  # fitz
        'pymupdf-layout>=0.1.0',  # pymupdf.layout
        'pymupdf4llm>=0.0.8',  # pymupdf4llm
        'camelot-py[cv]>=0.11.0',
        'tqdm>=4.66.0',
        'chromadb>=0.4.0',
        'requests>=2.31.0',
        'aiohttp>=3.9.0',
        'tiktoken>=0.5.0',
        'PyYAML>=6.0',
        'llama-index-core>=0.9.0',  # llama_index.core
    ],
    extras_require={
        'dev': [
            'pytest>=7.4.0',
            'pytest-asyncio>=0.21.0',
            'pytest-cov>=4.1.0',
            'pytest-mock>=3.12.0',
            'black>=23.0.0',
            'flake8>=6.0.0',
        ],
    },
    classifiers=[
        'Development Status :: 3 - Alpha',
        'Intended Audience :: Developers',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: 3.12',
    ],
    entry_points={
        'console_scripts': [
            # Add any CLI commands here if needed
        ],
    },
)

