
import gc
import traceback
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

class Generator:
    def __init__(self, model_name, max_new_tokens=100, log_path=None):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.log_path = Path(log_path) if log_path else None
        print(f"Loading generation model: {model_name}")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                low_cpu_mem_usage=True,
            )
            model_class = (
                AutoModelForCausalLM
                if "Qwen" in model_name
                else AutoModelForSeq2SeqLM
            )
            load_dtype = torch.bfloat16 if (
                "Qwen" in model_name and torch.device("cpu").type == "cpu"
            ) else torch.float32
            self.model = model_class.from_pretrained(
                model_name,
                low_cpu_mem_usage=True,
                torch_dtype=load_dtype,
            )
            self.loaded_dtype = str(load_dtype).replace("torch.", "")
        except Exception as error:
            self._log_error("model load failed", error)
            if hasattr(self, "model"):
                del self.model
            if hasattr(self, "tokenizer"):
                del self.tokenizer
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()
            if "Qwen" in model_name:
                raise
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    model_name,
                    low_cpu_mem_usage=True,
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    low_cpu_mem_usage=True,
                    torch_dtype=torch.float16,
                )
                self.loaded_dtype = "float16"
            except Exception:
                raise error
        self.device = torch.device("cpu")
        self.model.to(self.device)
        self.model.eval()

    def generate(self, question, context, instruction=None):
        prompt = (
            f"{instruction + chr(10) if instruction else ''}"
            f"Answer using only the following context. "
            f"If the context is insufficient, say that the answer is unknown.\n"
            f"Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:"
        )
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }
        try:
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                )
        except Exception as error:
            self._log_error("generation failed", error)
            raise
        return self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True,
        )

    def _log_error(self, message, error):
        if self.log_path is None:
            return
        with self.log_path.open("a", encoding="utf-8") as file:
            file.write(f"{message}: {error}\n")
            traceback.print_exception(
                type(error), error, error.__traceback__, file=file,
            )
            file.flush()

    def close(self):
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "tokenizer"):
            del self.tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()
