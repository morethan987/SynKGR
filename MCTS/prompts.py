"""Prompt template used by Stage-1/2 Alpaca/Qwen KoPA triple discriminators."""

ALPACA_PROMPT = (
    "Below is an instruction that describes a task, paired with an input that provides further context. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n"
    "Given a triple from a knowledge graph. Each triple consists of a head entity, a relation, and a tail entity. "
    "Please determine the correctness of the triple and response True or False.\n\n"
    "### Input:\n{input}\n\n### Response:\n{output}"
)

