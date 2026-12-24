"""Chapter 27 (docs/27-distilling-a-real-model.md), step 4: the student's answers before and after training, side by side.

    uv run --group llm llm/chat.py ["a question" ...]

Greedy decoding (always the most likely next token), so any difference comes
from the weights, not from sampling luck. Generation stops at <|im_end|>, the
end-of-turn token that training taught the student to produce.

Shows every trained model it finds in work/: the distilled student, and the plain
fine-tune if you made one (distill.py --kl 0 --ce 1 --out sft).
"""

from __future__ import annotations

import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import STUDENT, WORK

QUESTIONS = [
    "Explain in three sentences why the sky is blue.",
    "Write a Python function that checks whether a string is a palindrome.",
    "What are two pros and two cons of working from home?",
]


@torch.no_grad()
def answer(model, tok, question: str, max_new_tokens: int = 200) -> str:
    prompt = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                         eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


def main() -> int:
    questions = sys.argv[1:] or QUESTIONS
    tok = AutoTokenizer.from_pretrained(STUDENT)
    answers: dict[str, list[str]] = {}
    trained = {"after distillation": WORK / "student", "after plain fine-tuning": WORK / "sft"}
    models = {"before": STUDENT, **{name: path for name, path in trained.items() if path.exists()}}
    for name, path in models.items():
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to("cuda").eval()
        answers[name] = [answer(model, tok, q) for q in questions]
        del model
        torch.cuda.empty_cache()
    for i, q in enumerate(questions):
        print(f"### {q}\n")
        for name in answers:
            print(f"--- {name}:\n{answers[name][i]}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
