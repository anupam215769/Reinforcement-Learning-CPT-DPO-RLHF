import os
import torch
from datasets import load_dataset
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template
from trl import SFTTrainer, DPOTrainer, DPOConfig
from transformers import TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

# ==========================================
# 1. CONFIGURATION
# ==========================================
model_name = "Qwen/Qwen3.5-9B-Base"
books_dir = "./Books_GoT"         # Point this to your GoT .txt files
dpo_dir = "./DPOQueries_GoT"      # Point this to your GoT preference folder
max_seq_length = 4096 
load_in_4bit = True

# The System Prompt to enforce "Westeros" grounding
SYSTEM_PROMPT = "You are an archive of the Seven Kingdoms. You possess knowledge of the noble houses, the ancient histories, and the laws of Westeros. You do not know of any other world beyond the Known World. Concepts like 'Earth', 'Europe', or '21st Century' are alien to you."

# ==========================================
# 2. LOAD MODEL & TOKENIZER
# ==========================================
print(f"Loading {model_name}...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
    max_seq_length = max_seq_length,
    dtype = None,
    load_in_4bit = load_in_4bit,
)

# Apply LoRA (Rank 128 for deep knowledge rewrite)
model = FastLanguageModel.get_peft_model(
    model,
    r = 128, 
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 128,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
    use_rslora = True,
    loftq_config = None,
)

# Apply Qwen's native Chat Template for Phase 2 compatibility
tokenizer = get_chat_template(tokenizer, chat_template="chatml")

# ==============================================================================
# PHASE 1: CONTINUED PRE-TRAINING (CPT) - Reading the GoT Books
# ==============================================================================
print(f"--- STARTING PHASE 1: Loading GoT books from {books_dir} ---")
if not os.path.exists(books_dir):
    print(f"Warning: {books_dir} not found. Create it and add your .txt files.")
    book_files = []
else:
    book_files = [os.path.join(books_dir, f) for f in os.listdir(books_dir) if f.endswith('.txt')]

if book_files:
    cpt_dataset = load_dataset("text", data_files=book_files, split="train")

    def format_cpt_func(examples):
        texts = examples["text"]
        outputs = [text + tokenizer.eos_token for text in texts if text.strip()]
        return {"text": outputs}

    cpt_dataset = cpt_dataset.map(format_cpt_func, batched = True)

    cpt_trainer = SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        train_dataset = cpt_dataset,
        dataset_text_field = "text",
        max_seq_length = max_seq_length,
        dataset_num_proc = 2,
        packing = True, # Pack text tightly for CPT
        args = TrainingArguments(
            per_device_train_batch_size = 2,
            gradient_accumulation_steps = 4,
            warmup_steps = 50,
            num_train_epochs = 1,
            learning_rate = 2e-4, 
            fp16 = not is_bfloat16_supported(),
            bf16 = is_bfloat16_supported(),
            logging_steps = 10,
            save_strategy = "steps",
            save_steps = 100,
            save_total_limit = 2,
            optim = "adamw_8bit",
            weight_decay = 0.01,
            lr_scheduler_type = "linear",
            seed = 3407,
            output_dir = "outputs_got_cpt",
        ),
    )

    print("Executing Phase 1 (CPT)...")
    cpt_last_ckpt = get_last_checkpoint("outputs_got_cpt") if os.path.exists("outputs_got_cpt") else None
    if cpt_last_ckpt:
        print(f"Resuming Phase 1 from checkpoint: {cpt_last_ckpt}")
    cpt_trainer.train(resume_from_checkpoint=cpt_last_ckpt)
else:
    print("Skipping Phase 1: No text files found.")

# ==============================================================================
# PHASE 2: DIRECT PREFERENCE OPTIMIZATION (DPO) - Aligning Westerosi Persona
# ==============================================================================
print(f"--- STARTING PHASE 2: Loading preference data from {dpo_dir} ---")
if not os.path.exists(dpo_dir):
    print(f"Warning: {dpo_dir} not found. Create it and add your .json files.")
    dpo_files = []
else:
    dpo_files = [os.path.join(dpo_dir, f) for f in os.listdir(dpo_dir) if f.endswith(('.json', '.jsonl'))]

if dpo_files:
    dpo_dataset = load_dataset("json", data_files=dpo_files, split="train")

    def format_dpo_func(examples):
        """Format each example into prompt/chosen/rejected for DPOTrainer.
        The prompt includes the system message + user query via chat template.
        chosen/rejected are kept as raw assistant text strings.
        """
        prompts = []
        chosens = []
        rejecteds = []
        for prompt_text, chosen_text, rejected_text in zip(
            examples["prompt"], examples["chosen"], examples["rejected"]
        ):
            # Build the prompt as system + user message with generation prompt
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt_text},
            ]
            formatted_prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            prompts.append(formatted_prompt)
            chosens.append(chosen_text)
            rejecteds.append(rejected_text)
        return {"prompt": prompts, "chosen": chosens, "rejected": rejecteds}

    dpo_dataset = dpo_dataset.map(format_dpo_func, batched=True)

    dpo_trainer = DPOTrainer(
        model = model,
        ref_model = None,  # Unsloth handles the reference model internally
        tokenizer = tokenizer,
        train_dataset = dpo_dataset,
        max_length = max_seq_length,
        max_prompt_length = max_seq_length // 2,
        args = DPOConfig(
            per_device_train_batch_size = 2,
            gradient_accumulation_steps = 4,
            warmup_steps = 20,
            num_train_epochs = 1,
            learning_rate = 5e-7,  # Much lower LR for DPO
            beta = 0.1,           # KL divergence penalty coefficient
            fp16 = not is_bfloat16_supported(),
            bf16 = is_bfloat16_supported(),
            logging_steps = 10,
            save_strategy = "steps",
            save_steps = 100,
            save_total_limit = 2,
            optim = "adamw_8bit",
            weight_decay = 0.01,
            lr_scheduler_type = "linear",
            seed = 3407,
            output_dir = "outputs_got_dpo",
        ),
    )

    print("Executing Phase 2 (DPO)...")
    dpo_last_ckpt = get_last_checkpoint("outputs_got_dpo") if os.path.exists("outputs_got_dpo") else None
    if dpo_last_ckpt:
        print(f"Resuming Phase 2 from checkpoint: {dpo_last_ckpt}")
    dpo_trainer.train(resume_from_checkpoint=dpo_last_ckpt)
else:
    print("Skipping Phase 2: No JSON/JSONL files found.")

# ==========================================
# 3. SAVE THE FINAL MODEL
# ==========================================
save_path = "got_qwen_final"
print(f"Saving final model adapters to {save_path}...")
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)

print("Pipeline Complete! Your Game of Thrones Archive model is ready.")
