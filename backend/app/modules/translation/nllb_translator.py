import asyncio
from typing import Optional

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from backend.app.core.config import TranslationConfig
from backend.app.core.exceptions import ModelLoadError, TranslationError
from backend.app.core.logging import get_logger
from backend.app.interfaces.base_translator import BaseTranslator

logger = get_logger("translation")

LANG_MAP = {
    "eng": "eng_Latn",
    "vie": "vie_Latn",
    "zho": "zho_Hans",
    "jpn": "jpn_Jpan",
    "kor": "kor_Hang",
    "fra": "fra_Latn",
    "deu": "deu_Latn",
    "spa": "spa_Latn",
}

CONTEXT_SEPARATOR = " ||| "
CONTEXT_MAX_LENGTH = 200


class NLLBTranslator(BaseTranslator):
    def __init__(self, config: TranslationConfig) -> None:
        self.config = config
        self.model: Optional[AutoModelForSeq2SeqLM] = None
        self.tokenizer: Optional[AutoTokenizer] = None

    def load_model(self) -> None:
        try:
            logger.info("Loading NLLB model: %s", self.config.model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.config.model_name)

            if self.config.device == "cuda" and torch.cuda.is_available():
                self.model = self.model.cuda()

            self.model.eval()
            logger.info("NLLB model loaded successfully")
        except Exception as e:
            raise ModelLoadError(self.config.model_name) from e

    def _translate_sync(
        self,
        text: str,
        source_lang: str = "eng",
        target_lang: str = "vie",
        context: Optional[str] = None,
    ) -> str:
        if self.model is None or self.tokenizer is None:
            raise TranslationError("Model not loaded. Call load_model() first.")

        src_lang = LANG_MAP.get(source_lang, source_lang)
        tgt_lang = LANG_MAP.get(target_lang, target_lang)

        self.tokenizer.src_lang = src_lang

        input_text = text
        if context and context.strip():
            ctx = context.strip()[-CONTEXT_MAX_LENGTH:]
            input_text = f"{ctx}{CONTEXT_SEPARATOR}{text}"

        inputs = self.tokenizer(input_text, return_tensors="pt", padding=True)

        if self.config.device == "cuda" and torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            generated_tokens = self.model.generate(
                **inputs,
                forced_bos_token_id=self.tokenizer.convert_tokens_to_ids(tgt_lang),
                max_length=self.config.max_length,
                num_beams=1,
            )

        result = self.tokenizer.batch_decode(
            generated_tokens, skip_special_tokens=True
        )[0]

        if context and CONTEXT_SEPARATOR in input_text:
            parts = result.split(CONTEXT_SEPARATOR, 1)
            if len(parts) > 1:
                result = parts[-1].strip()

        return result

    async def translate(
        self,
        text: str,
        source_lang: str = "eng",
        target_lang: str = "vie",
        context: Optional[str] = None,
    ) -> str:
        try:
            result = await asyncio.to_thread(
                self._translate_sync, text, source_lang, target_lang, context
            )
            logger.debug("Translated: %s -> %s", text[:50], result[:50])
            return result
        except Exception as e:
            raise TranslationError(f"Translation failed: {str(e)}") from e

    def unload_model(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        logger.info("NLLB model unloaded")
