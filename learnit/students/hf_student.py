"""Hugging Face causal-LM student for real LLM self-teaching.

Design fixes over the original script:
- Answers are scored by comparing the A/B/C/D token logits at the next
  position, not by generating text and checking startswith().
- Fine-tuning is label-masked: loss is computed only on the answer
  letter token, on teacher-corrected failures plus replayed examples
  the student already answers correctly.
- Pad token is set explicitly (falls back to EOS) and padding side is
  handled for scoring vs training.
- torch/transformers are imported lazily, so the core package runs
  without them. Checkpoints are saved only when explicitly requested,
  not a full model dump every generation. For validation checkpoint
  selection the engine keeps one in-memory snapshot (state_dict copied
  to CPU) of the best-validation generation and restores it at the end.

This path needs torch + a GPU (or patience) and is NOT executed on the
development VM (no torch, ~1 GiB free RAM). Its pure logic (prompt
formatting, letter parsing, label masking, logit choice,
snapshot/restore plumbing) is unit-tested with fakes; the model code
itself is verified on Colab (see README), not here.
"""

from __future__ import annotations

from ..tasks import LETTERS, Question
from ..teachers import parse_letter
from .base import Student, StudentProfile


def format_prompt(question: Question) -> str:
    return ("Answer the multiple-choice question with a single letter.\n\n"
            f"{question.prompt()}\nAnswer:")


def format_training_text(question: Question, answer_index: int) -> str:
    return f"{format_prompt(question)} {LETTERS[answer_index]}"


def build_labels(prompt_ids: list[int], full_ids: list[int],
                 pad_id: int | None = None) -> list[int]:
    """Label-mask everything except the final answer token(s).

    Pure function (no torch) so it can be unit-tested with fake ids.
    """
    if len(full_ids) <= len(prompt_ids):
        raise ValueError("full sequence must extend the prompt")
    labels = [-100] * len(prompt_ids) + list(full_ids[len(prompt_ids):])
    if pad_id is not None:
        labels = [-100 if token == pad_id else label
                  for token, label in zip(full_ids, labels)]
    return labels


def choose_from_logits(logits, letter_token_ids: list[int]) -> int:
    """Pick the choice whose letter token has the highest logit.

    Works with a plain list of floats (tests) or a torch tensor row.
    """
    values = [float(logits[token_id]) for token_id in letter_token_ids]
    return max(range(len(values)), key=lambda i: values[i])


def parse_answer_text(text: str) -> int | None:
    return parse_letter(text)


def clone_state_dict(state: dict) -> dict:
    """Deep-copy a state_dict, moving tensors to CPU.

    Tensor-like values (anything with detach/clone/cpu) are cloned so
    later training cannot mutate the snapshot; other values are
    deep-copied. No torch import needed, so this is unit-testable with
    fakes on a machine without torch.
    """
    import copy

    cloned = {}
    for key, value in state.items():
        if hasattr(value, "detach") and hasattr(value, "clone"):
            tensor = value.detach().clone()
            cloned[key] = tensor.cpu() if hasattr(tensor, "cpu") else tensor
        else:
            cloned[key] = copy.deepcopy(value)
    return cloned


def restore_state_dict(model, state: dict) -> None:
    """Load a cloned state_dict back into a model.

    ``load_state_dict`` copies values into the model's existing
    parameters, so CPU snapshot tensors restore correctly into a model
    living on GPU. The state is cloned again on the way in so the
    snapshot stays pristine if it is ever restored twice.
    """
    model.load_state_dict(clone_state_dict(state))


class HFStudent(Student):
    def __init__(self, profile: StudentProfile, model_id: str,
                 device: str | None = None):
        self.profile = profile
        self.model_id = model_id
        self.device = device
        self._model = None
        self._tokenizer = None
        self._letter_token_ids: list[int] = []

    def _load(self):
        if self._model is not None:
            return self._model, self._tokenizer
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "HF student needs torch and transformers: "
                "pip install -r requirements-hf.txt") from exc
        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = AutoModelForCausalLM.from_pretrained(self.model_id)
        model.to(device)
        model.eval()
        self._letter_token_ids = [
            tokenizer.encode(f" {letter}", add_special_tokens=False)[-1]
            for letter in LETTERS
        ]
        self._model, self._tokenizer, self.device = model, tokenizer, device
        return model, tokenizer

    def predict(self, question: Question) -> int:
        import torch

        model, tokenizer = self._load()
        tokenizer.padding_side = "left"
        inputs = tokenizer(format_prompt(question), return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1]
        return choose_from_logits(logits, self._letter_token_ids)

    def learn(self, corrections: list[tuple[Question, int]]) -> float:
        if not corrections:
            return 0.0
        import torch

        model, tokenizer = self._load()
        tokenizer.padding_side = "right"
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.profile.learning_rate * 1e-5)
        model.train()
        total_loss, steps = 0.0, 0
        for _ in range(max(1, self.profile.epochs // 10)):
            for question, target in corrections:
                prompt_ids = tokenizer(
                    format_prompt(question), add_special_tokens=False)["input_ids"]
                full_ids = tokenizer(
                    format_training_text(question, target),
                    add_special_tokens=False)["input_ids"]
                labels = build_labels(prompt_ids, full_ids,
                                      tokenizer.pad_token_id)
                input_ids = torch.tensor([full_ids], device=self.device)
                label_ids = torch.tensor([labels], device=self.device)
                output = model(input_ids=input_ids, labels=label_ids)
                output.loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                total_loss += float(output.loss.item())
                steps += 1
        model.eval()
        return total_loss / steps if steps else 0.0

    def snapshot(self) -> dict:
        """CPU copy of the model weights for checkpoint selection.

        One snapshot of a 0.5B model is roughly 1-2 GB of host RAM
        depending on dtype; the engine keeps only the best-validation
        one and drops the previous snapshot when a better generation
        replaces it.
        """
        model, _ = self._load()
        return clone_state_dict(model.state_dict())

    def restore(self, snapshot: dict) -> None:
        model, _ = self._load()
        restore_state_dict(model, snapshot)
        if hasattr(model, "eval"):
            model.eval()

    def save_checkpoint(self, path: str) -> None:
        model, tokenizer = self._load()
        model.save_pretrained(path)
        tokenizer.save_pretrained(path)
