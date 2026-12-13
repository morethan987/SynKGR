import os
import sys
from typing import List, Optional
import fire
import torch
import transformers
from datasets import load_dataset
from kopa import KoPAWithAdapter
from peft import (
    LoraConfig,
    get_peft_model,
    set_peft_model_state_dict,
)
from transformers import AutoModelForCausalLM, AutoTokenizer

def train(
    # model/data params
    base_model: str = "",  # the only required argument
    data_path: str = "YOUR DATA PATH",
    output_dir: str = "./lora-alpaca",
    root_dir: str = "./",
    # training hyperparams
    batch_size: int = 16,
    micro_batch_size: int = 16,
    num_epochs: int = 2,
    learning_rate: float = 3e-4,
    cutoff_len: int = 512,
    val_set_size: int = 0,
    # lora hyperparams
    lora_r: int = 16,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    lora_target_modules: Optional[List[str]] = None,
    num_prefix: int = 1,
    # llm hyperparams
    train_on_inputs: bool = False,  # if False, masks out inputs in loss
    add_eos_token: bool = False,
    train_sampling_strategy: str = "random",
    llm_dim: Optional[int] = None,
    resume_from_checkpoint: Optional[str] = None,
    kge_model: str = "data/CoDeX-S.pth",
    gradient_checkpointing: bool = False,
):
    if lora_target_modules is None:
        lora_target_modules = ["q_proj", "v_proj"]
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        print(
            f"Training Alpaca-LoRA model with params:\n"
            f"base_model: {base_model}\n"
            f"data_path: {data_path}\n"
            f"output_dir: {output_dir}\n"
            f"batch_size: {batch_size}\n"
            f"micro_batch_size: {micro_batch_size}\n"
            f"num_epochs: {num_epochs}\n"
            f"learning_rate: {learning_rate}\n"
            f"cutoff_len: {cutoff_len}\n"
            f"val_set_size: {val_set_size}\n"
            f"lora_r: {lora_r}\n"
            f"num_prefix: {num_prefix}\n"
            f"lora_alpha: {lora_alpha}\n"
            f"lora_dropout: {lora_dropout}\n"
            f"lora_target_modules: {lora_target_modules}\n"
            f"train_on_inputs: {train_on_inputs}\n"
            f"add_eos_token: {add_eos_token}\n"
            f"train_sampling_strategy: {train_sampling_strategy}\n"
            f"resume_from_checkpoint: {resume_from_checkpoint or False}\n"

            f"kge model: {kge_model}\n"
        )
    sys.path.append(root_dir)
    from MCTS.prompts import ALPACA_PROMPT

    assert (base_model), "Please specify a --base_model, e.g. --base_model='huggyllama/llama-7b'"
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    ddp = world_size != 1
    gradient_accumulation_steps = max(1, batch_size // (micro_batch_size * world_size))
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map={"": local_rank},
    )
    model_hidden_size = int(model.config.hidden_size)
    if llm_dim is None or int(llm_dim) != model_hidden_size:
        if local_rank == 0:
            print(
                f"[finetune] Using model.config.hidden_size={model_hidden_size} "
                f"(overriding llm_dim={llm_dim})"
            )
        llm_dim = model_hidden_size
    else:
        llm_dim = int(llm_dim)

    tokenizer = AutoTokenizer.from_pretrained(base_model)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = (
            tokenizer.unk_token_id
            if tokenizer.unk_token_id is not None
            else tokenizer.eos_token_id
        )
    tokenizer.padding_side = "left"  # Allow batched inference

    def tokenize(prompt, add_eos_token=True):
        result = tokenizer(
            prompt,
            truncation=True,
            max_length=cutoff_len,
            padding=False,
            return_tensors=None,
        )
        if (
            result["input_ids"][-1] != tokenizer.eos_token_id
            and len(result["input_ids"]) < cutoff_len
            and add_eos_token
        ):
            result["input_ids"].append(tokenizer.eos_token_id)
            result["attention_mask"].append(1)

        result["labels"] = result["input_ids"].copy()
        return result

    def generate_and_tokenize_prompt(data_point):
        full_prompt = ALPACA_PROMPT.format(
            input=data_point["input"],
            output=data_point["output"]
        )
        tokenized_full_prompt = tokenize(full_prompt)
        if not train_on_inputs:
            user_prompt = ALPACA_PROMPT.format(
                input=data_point["input"],
                output=""
            )
            tokenized_user_prompt = tokenize(
                user_prompt, add_eos_token=add_eos_token
            )
            user_prompt_len = len(tokenized_user_prompt["input_ids"])

            if add_eos_token:
                user_prompt_len -= 1

            tokenized_full_prompt["labels"] =[-100] * user_prompt_len + tokenized_full_prompt["labels"][user_prompt_len:]
        return tokenized_full_prompt

    config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=lora_target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    if gradient_checkpointing:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
    slama_model = KoPAWithAdapter(
        model=model,
        num_prefix=num_prefix,
        kge_model=kge_model,
        llm_dim=llm_dim)

    if data_path.endswith(".json") or data_path.endswith(".jsonl"):
        data = load_dataset("json", data_files=data_path)
    else:
        data = load_dataset(data_path)

    if resume_from_checkpoint:
        checkpoint_name = os.path.join(resume_from_checkpoint, "pytorch_model.bin")
        if not os.path.exists(checkpoint_name):
            checkpoint_name = os.path.join(resume_from_checkpoint, "adapter_model.bin")
            resume_from_checkpoint = None
        if os.path.exists(checkpoint_name):
            print(f"Restarting from {checkpoint_name}")
            adapters_weights = torch.load(checkpoint_name)
            set_peft_model_state_dict(model, adapters_weights)
        else:
            print(f"Checkpoint {checkpoint_name} not found")

    model.print_trainable_parameters()

    map_workers = min(8, os.cpu_count() or 1)
    if val_set_size > 0:
        train_val = data["train"].train_test_split(
            test_size=val_set_size, shuffle=True, seed=42
        )
        train_data = train_val["train"].shuffle(seed=42).map(generate_and_tokenize_prompt, num_proc=map_workers)
        val_data = train_val["test"].shuffle(seed=42).map(generate_and_tokenize_prompt, num_proc=map_workers)
    else:
        train_data = data["train"].shuffle(seed=42).map(generate_and_tokenize_prompt, num_proc=map_workers)
        val_data = None


    trainer = transformers.Trainer(
        model=slama_model,
        train_dataset=train_data,
        eval_dataset=val_data,
        args=transformers.TrainingArguments(
            per_device_train_batch_size=micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=100,
            num_train_epochs=num_epochs,
            learning_rate=learning_rate,
            fp16=False,
            bf16=True,
            logging_steps=10,
            optim="adamw_torch",
            eval_strategy="steps" if val_set_size > 0 else "no",
            save_strategy="no",
            eval_steps=None,
            output_dir=output_dir,
            load_best_model_at_end=False,
            dataloader_num_workers=4,
            ddp_find_unused_parameters=False if ddp else None,
            train_sampling_strategy=train_sampling_strategy,
            report_to="none",
            run_name=None,
        ),
        data_collator=transformers.DataCollatorForSeq2Seq(
            tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
        ),
    )
    model.config.use_cache = False
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    if not ddp or local_rank == 0:
        os.makedirs(output_dir, exist_ok=True)
        slama_model.llama_model.save_pretrained(output_dir)
        torch.save(slama_model.embeddings, os.path.join(output_dir, "embeddings.pth"))

    print("\n If there's a warning about missing keys above, please disregard :)")

if __name__ == "__main__":
    fire.Fire(train)
