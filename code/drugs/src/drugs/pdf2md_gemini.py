#!/usr/bin/env python3
import argparse
import base64
import json
import os
import pathlib
import sys
from typing import Iterable, List

import requests
from tqdm import tqdm


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def encode_pdf_to_data_url(pdf_path: pathlib.Path) -> str:
    encoded = base64.b64encode(pdf_path.read_bytes()).decode("utf-8")
    return f"data:application/pdf;base64,{encoded}"


def build_payload(
    data_url: str,
    prompt: str,
    model: str,
    pdf_engine: str,
) -> dict:
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "file",
                        "file": {
                            "filename": "document.pdf",
                            "file_data": data_url,
                        },
                    },
                ],
            }
        ],
        "plugins": [
            {
                "id": "file-parser",
                "pdf": {"engine": pdf_engine},
            }
        ],
    }


def call_openrouter(api_key: str, payload: dict) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    response = requests.post(
        OPENROUTER_URL,
        headers=headers,
        json=payload,
        timeout=120,
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"OpenRouter API error {response.status_code}: {response.text}"
        )
    data = response.json()
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        raise RuntimeError(f"Unexpected API response: {json.dumps(data, indent=2)}") from exc

    if isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                text_parts.append(part.get("text", ""))
            else:
                text_parts.append(str(part))
        content = "\n".join(text_parts)
    return content if isinstance(content, str) else str(content)


def gather_pdf_files(input_path: pathlib.Path) -> List[pathlib.Path]:
    if input_path.is_file():
        if input_path.suffix.lower() != ".pdf":
            raise ValueError(f"File does not have .pdf extension: {input_path}")
        return [input_path]
    if input_path.is_dir():
        pdfs = sorted(p for p in input_path.rglob("*.pdf"))
        if not pdfs:
            raise ValueError(f"No PDF files found in directory: {input_path}")
        return pdfs
    raise ValueError(f"Input path does not exist: {input_path}")


def convert_pdf_to_markdown(
    pdf_path: pathlib.Path,
    output_path: pathlib.Path,
    api_key: str,
    prompt: str,
    model: str,
    pdf_engine: str,
    overwrite: bool,
) -> None:
    if output_path.exists() and not overwrite:
        return
    data_url = encode_pdf_to_data_url(pdf_path)
    payload = build_payload(data_url, prompt, model, pdf_engine)
    markdown = call_openrouter(api_key, payload)
    output_path.write_text(markdown, encoding="utf-8")


def run_cli(args: argparse.Namespace) -> None:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENROUTER_API_KEY environment variable is not set.")

    input_path = pathlib.Path(args.input).expanduser().resolve()
    output_dir = pathlib.Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    pdf_files = gather_pdf_files(input_path)

    with tqdm(total=len(pdf_files), desc="Converting PDFs", unit="file") as progress:
        for pdf_path in pdf_files:
            relative = pdf_path.stem + ".md"
            if input_path.is_dir():
                subdir = pdf_path.parent.relative_to(input_path)
                target_dir = output_dir / subdir
                target_dir.mkdir(parents=True, exist_ok=True)
                output_path = target_dir / relative
            else:
                output_path = output_dir / relative

            try:
                convert_pdf_to_markdown(
                    pdf_path=pdf_path,
                    output_path=output_path,
                    api_key=api_key,
                    prompt=args.prompt,
                    model=args.model,
                    pdf_engine=args.engine,
                    overwrite=args.overwrite,
                )
            except Exception as exc:
                progress.write(f"[ERROR] {pdf_path}: {exc}")
            progress.update(1)


def parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert PDF files to Markdown via OpenRouter."
    )
    parser.add_argument(
        "input",
        help="Path to a PDF file or directory containing PDFs.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default="./markdown",
        help="Directory to write Markdown files (default: ./markdown).",
    )
    parser.add_argument(
        "--model",
        default="google/gemini-3-pro-preview",
        help="OpenRouter model identifier (default: google/gemini-3-pro-preview).",
    )
    parser.add_argument(
        "--prompt",
        default="Convert this PDF into well-structured Markdown. Preserve headings, lists, tables, and other formatting wherever possible.",
        help="Prompt text sent alongside each PDF.",
    )
    parser.add_argument(
        "--engine",
        default="native",
        help="PDF parsing engine to request from the file-parser plugin (default: native).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing Markdown files instead of skipping them.",
    )
    return parser.parse_args(argv)


def main() -> None:
    try:
        args = parse_args(sys.argv[1:])
        run_cli(args)
    except Exception as exc:
        print(f"Fatal error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
