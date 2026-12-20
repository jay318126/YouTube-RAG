"""Load the local Hugging Face text-generation model."""

import torch

from langchain_huggingface import HuggingFacePipeline

from youtube_rag.config import (
    LLM_MODEL,
    MAX_NEW_TOKENS,
    TEMPERATURE
)


def load_llm():

    use_gpu = torch.cuda.is_available()

    llm = HuggingFacePipeline.from_model_id(

        model_id=LLM_MODEL,

        task="text-generation",

        device=0 if use_gpu else -1,

        model_kwargs={
            "torch_dtype": (
                torch.float16 if use_gpu
                else torch.float32
            ),
            "low_cpu_mem_usage": True
        },

        pipeline_kwargs={
            "max_new_tokens": MAX_NEW_TOKENS,
            "temperature": TEMPERATURE,
            "do_sample": True,
            "return_full_text": False
        }
    )

    return llm