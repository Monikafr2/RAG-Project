"""
OpenRouter client with token and cost tracking
"""
import os
from asyncio import timeout

import requests
import aiohttp
import asyncio
import tiktoken
import random
from collections import defaultdict
from typing import Dict, Any, Optional



class OpenRouterConfig:
    __slots__ = ("url", "apikey")
    """
    OpenRouter configuration
    """
    def __init__(self):
        # set base url
        self.url = "https://openrouter.ai/api/v1"

        # Get openrouter api key
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise ValueError("[ ERROR ] OPENROUTER_API_KEY is not set")
        
        apikey = os.environ.get("OPENROUTER_API_KEY")
        if not self._validate_keyformat(apikey):
            raise ValueError("[ ERROR ] Invalid API KEY format")
        self.apikey = apikey
    
    @staticmethod
    def _validate_keyformat(apikey: str) -> bool:
        """
        Validate openrouter api key

        Args:
            apikey (str): API key string

        Return:
            (bool): False if format is invalid
        """
        if not apikey or len(apikey) < 20:
            return False
        if not apikey.startswith("sk-or-"):
            print("[ WARNING ] API key doesn't match expected OpenRouter format")
        return True


def usagedict() -> dict:
    """
    Tokens usage dict
    """
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0
    }


def get_price_info(models_info: list[dict]) -> dict:
    """
    Extract price info from models info

    Args:
        models_info (list[dict]): list of dict(s) with models info

    Return:
        (dict): dict with model name as a key and dict with pricing info as values
    """
    res = dict()
    for single_info in models_info:
        res[single_info["id"]] = {
            "is_free": single_info.get("pricing", {}).get("is_free", False),
            "prompt_price": float(single_info.get("pricing", {}).get("prompt", 0.0)),
            "completion_price": float(single_info.get("pricing", {}).get("completion", 0.0)),
        }
    return res


class Usage:
    """
    Usage
    """
    def __init__(self, models_info: list[dict]):
        """
        Usage initialization

        Args:
            models_info (list[dict]): info about models from openrouter api
        """
        self.reset()
        self.pricing_info = get_price_info(models_info)

    def reset(self):
        """
        Reset usage
        """
        self.usage = defaultdict(usagedict)

    @staticmethod
    def calculate_cost(n_prompt_tokens: int, n_completion_tokens: int, pricing_info: dict) -> float:
        """
        Calculate cost

        Args:
            n_prompt_tokens (int): n-prompt tokens
            n_completion_tokens (int): n-completion tokens
            pricing_info (dict): pricing info 

        Return:
            (float): cost of tokens
        """
        if pricing_info.get("is_free"):
            return 0.0
        prompt_cost = n_prompt_tokens * pricing_info.get("prompt_price", 0.0)
        completion_cost = n_completion_tokens * pricing_info.get("completion_price", 0.0)
        return prompt_cost + completion_cost

    @staticmethod
    def count_tokens(text: str, model_name: str):
        """
        Count tokens

        Args:
            text (str): text to evaluate
            model_name (str): model name in format: "anthropic/sonnet-4"
        """
        default_tokenizer = "cl100k_base"
        if not model_name:
            encoding = tiktoken.get_encoding(default_tokenizer)
        else:
            try:
                model_name = model_name.split("/")[-1]
                encoding = tiktoken.encoding_for_model(model_name)
            except KeyError:
                encoding = tiktoken.get_encoding(default_tokenizer)
        # text -> tokens
        tokens = encoding.encode(text)
        return len(tokens)

    def usage_cost(self):
        """
        Calculate usage cost
        """
        costs = 0.0
        for model_name in self.usage:
            costs += self.calculate_cost(
                self.usage[model_name]["prompt_tokens"],
                self.usage[model_name]["completion_tokens"],
                self.pricing_info[model_name]
            )
        return costs

    def update_cost(self, n_prompt_tokens: int, n_completions_tokens: int, model_name: str):
        """
        Update cost

        Args:
            n_prompt_tokens (int): n-prompt tokens
            n_completion_tokens (int): n-completion tokens
            model_name (str): model name
        """
        if model_name not in self.usage:
            self.usage[model_name] = {"prompt_tokens": 0, "completion_tokens": 0}
        self.usage[model_name]["prompt_tokens"] += n_prompt_tokens
        self.usage[model_name]["completion_tokens"] += n_completions_tokens




class OpenRouter:
    """
    OpenRouter
    """
    def __init__(self):
        """
        OpenRouter client with:
        - model listing
        - token counting
        - cost calculation
        - session usage accumulation
        - async prompt sending
        """
        self.cfg = OpenRouterConfig()
        self.info = None
        self.info = self._models_info()
        self.usage = Usage(self.info)

    def _models_info(self) -> dict:
        """
        Get models info from openrouter REST API

        Return:
            (dict): dictionary with models info from REST API
        """
        if not self.info:
            url = f"{self.cfg.url}/models"
            response = requests.get(
                url,
                headers={
                    "Authorization": f"Bearer {self.cfg.apikey}",
                    "Content-Type": "application/json",
                },
            )
            if response.status_code == 200:
                self.info = response.json()["data"]
            else:
                raise Exception(f"[ ERROR ] Error fetching models info: {response.status_code}")
        return self.info

    def get_model_info(self, model_name: str) -> dict:
        """
        Get info about single model

        Args:
            model_name (str): model name

        Return:
            (dict|None): dictionary with model info or None if model is not available
        """
        models = self._models_info()
        for model in models:
            if model["id"] == model_name:
                return model
        return None

    async def send(
        self,
        prompt: Optional[str],
        model: str,
        temperature: float = 0.7,
        system: Optional[str] = None,
        extra_params: Optional[Dict[str, Any]] = None,
        max_retries: int = 7,
        initial_backoff: float = 1.0,
        max_backoff: float = 10.0,
        timeout: int = 90
    ) -> dict:
        """
        Send prompt/messages asynchronously to OpenRouter and returns structured result.

        Args:
            prompt (str): prompt
            model (str): model name
            temperature (float): temperature (default: 0.7)
            system (str): system prompt
            extra_params (dict): extra params for payload
            max_retries (int): max retries
            initial_backoff (float): initial backoff
            max_backoff (float): max backoff
            timeout (int): timeout

        Returns:
            (dict): dict with:
                - text - model output
                - usage - per-request token
                - cost - per-usage cost
        """
        # prepare messages and payload
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        if prompt:
            messages.append({"role": "user", "content": prompt})

        if not messages:
            raise ValueError("[ ERROR ] Either `prompt` or `system` must be provided to send a request")

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }

        if extra_params:
            payload.update(extra_params)

        url = f"{self.cfg.url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.cfg.apikey}",
            "Content-Type": "application/json",
        }

        # async request to openrouter with retry
        for attempt in range(1, max_retries + 1):
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                       url,
                        headers=headers,
                        json=payload,
                        timeout = timeout
                    ) as r:
                        if r.status == 200:
                            resp = await r.json()
                            break
                        elif r.status in {429, 500, 502, 503, 504}:
                            wait_time = min(max_backoff, initial_backoff * 2 ** (attempt - 1))
                            jitter = random.uniform(0, 0.5)
                            print(f"[ WARNING ] OpenRouter transient error {r.status}, retrying in {wait_time + jitter:.1f}s...")
                            await asyncio.sleep(wait_time + jitter)
                            continue
                        else:
                            text = await r.text()
                            raise RuntimeError(f"[ ERROR ] Non-retryable API error {r.status}: {text}")

            except (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, asyncio.TimeoutError) as e:
                wait_time = min(max_backoff, initial_backoff * 2 ** (attempt - 1))
                print(f"[ WARNING ] Network error ({e}), retrying in {wait_time:.1f}s... (attempt {attempt}/{max_retries})")
                await asyncio.sleep(wait_time + random.uniform(0, 0.3))
                continue

            except Exception as e:
                print(f"[ WARNING ] Unexpected error during send(): {type(e).__name__} - {e}")
                if attempt == max_retries:
                    raise
                await asyncio.sleep(1)
                continue
        else:
            raise RuntimeError(f"[ ERROR ] Failed to reach OpenRouter API after {max_retries} attempts")

        # response validation
        if "choices" not in resp:
            raise RuntimeError(f"[ ERROR ] Invalid Openrouter response: {resp}")

        text = resp["choices"][0]["message"]["content"]

        # token usage
        usage = resp.get("usage", {})
        n_prompt_tokens = usage.get("prompt_tokens", 0)
        n_completion_tokens = usage.get("completion_tokens", 0)
        n_total_tokens = usage.get("total_tokens", n_prompt_tokens + n_completion_tokens)

        self.usage.update_cost(n_prompt_tokens, n_completion_tokens, model)
        query_cost = self.usage.calculate_cost(n_prompt_tokens, n_completion_tokens, self.usage.pricing_info[model])

        return {
            "text" : text,
            "usage": {
                "prompt_tokens": n_prompt_tokens,
                "completion_tokens": n_completion_tokens,
                "total_tokens": n_total_tokens
            },
            "cost": query_cost
        }

    async def embed(
        self,
        text: str,
        model: str = "openai/text-embedding-3-large",
        max_retries: int = 5,
        initial_backoff: float = 1.0,
        max_backoff: float = 10.0,
        timeout: int = 90
    ) -> dict:
        """
        Get embeddings from OpenRouter with retry and exponential backoff.

        Args:
            text (str): Input text to embed.
            model (str): Embedding model name (default: text-embedding-3-large)
            max_retries (int): max retries
            initial_backoff (float): initial backoff
            max_backoff (float): max backoff
            timeout (int): timeout

        Returns:
            dict: {
                "embedding": list[float],
                "usage": {
                    "prompt_tokens": int,
                    "total_tokens": int
                }
            }
        """

        url = f"{self.cfg.url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.cfg.apikey}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "input": text
        }

        for attempt in range(1, max_retries + 1):
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.post(url, headers=headers, json=payload, timeout=timeout) as resp:
                        if resp.status == 200:
                            data = await resp.json()
                            if "data" not in data or not data["data"]:
                                raise RuntimeError(f"[ ERROR ] Invalid embedding response: {data}")

                            embedding = data["data"][0]["embedding"]
                            usage_info = data.get("usage", {})

                            n_prompt_tokens = usage_info.get("prompt_tokens", 0)
                            n_total_tokens = usage_info.get("total_tokens", n_prompt_tokens)

                            # Track usage cost
                            self.usage.update_cost(
                                n_prompt_tokens,
                                0,  # embeddings don't have completion tokens
                                model,
                            )
                            cost = self.usage.calculate_cost(
                                n_prompt_tokens,
                                0,
                                self.usage.pricing_info.get(model, {"is_free": False, "prompt_price": 0.0, "completion_price": 0.0})#self.usage.pricing_info[model]
                            )

                            return {
                                "embedding": embedding,
                                "usage": {
                                    "prompt_tokens": n_prompt_tokens,
                                    "total_tokens": n_total_tokens,
                                },
                                "cost": cost,
                            }

                        elif resp.status in {429, 500, 502, 503, 504}:
                            wait_time = min(max_backoff, initial_backoff * 2 ** (attempt - 1))
                            jitter = random.uniform(0, 0.5)
                            print(f"[ WARNING ] Embedding transient error {resp.status}, retrying in {wait_time + jitter:.1f}s...")
                            await asyncio.sleep(wait_time + jitter)
                            continue

                        else:
                            text_error = await resp.text()
                            print(f"[ ERROR ] Non-retryable API error {resp.status}: {text_error}")
                            return {"embedding": None, "usage": {}, "cost": 0.0}

            except (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, asyncio.TimeoutError) as e:
                wait_time = min(max_backoff, initial_backoff * 2 ** (attempt - 1))
                print(f"[ WARNING ]️ Network error ({e}), retrying in {wait_time:.1f}s... (attempt {attempt}/{max_retries})")
                await asyncio.sleep(wait_time + random.uniform(0, 0.3))
                continue

            except Exception as e:
                print(f"[ ERROR ] Unexpected error during embed(): {type(e).__name__} - {e}")
                if attempt == max_retries:
                    raise
                await asyncio.sleep(1)
                continue

        print(f"[ ERROR ] Failed to fetch embedding after {max_retries} attempts for text: {text[:60]!r}")
        return {"embedding": None, "usage": {}, "cost": 0.0}

