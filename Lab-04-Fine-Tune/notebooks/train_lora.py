import os
import subprocess
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig


if torch.cuda.is_available():
    device = torch.device("cuda")
    gpu_info = f"CUDA: {torch.cuda.get_device_name(0)}"
elif torch.backends.mps.is_available():
    device = torch.device("mps")
    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"]).decode().strip()
    mem_gb = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).decode().strip()) // (1024**3)
    gpu_info = f"Apple Silicon MPS ({chip}, {mem_gb} GB Unified Memory)"
else:
    device = torch.device("cpu")
    gpu_info = "CPU"

print(f"Using device: {device} | {gpu_info}\n")


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


qa_pairs = [
    ("What are your store opening hours?", "ByteCraft Computer Shop is open Monday to Saturday from 9:00 AM to 7:00 PM, and closed on Sundays."),
    ("Where is ByteCraft Computer Shop located?", "We are located at 42 Tech Park Avenue, Suite 104."),
    ("Do you offer PC diagnostic services?", "Yes, we run full hardware and software diagnostics for desktops and laptops starting at $35."),
    ("How long does a standard PC diagnostic take?", "Most standard diagnostics are completed within 24 hours."),
    ("Do you build custom gaming PCs?", "Yes, we build custom gaming, workstation, and budget desktops tailored to your parts list and budget."),
    ("What is your custom PC assembly fee?", "Custom PC assembly and cable management costs $75, excluding component prices."),
    ("Do you offer a warranty on repairs?", "Yes, all repair labor and replacement parts come with a 90-day shop warranty."),
    ("Can I trade in my old laptop or GPU?", "Yes, we accept working laptops, GPUs, CPUs, and RAM for store credit after an in-store inspection."),
    ("Do you do data recovery from dead hard drives?", "We offer basic logical data recovery in-house; severe physical platter damage is referred to a cleanroom partner."),
    ("How much does a Windows or Linux OS installation cost?", "Clean OS installation with essential drivers costs $45."),
    ("Can you upgrade my laptop RAM and SSD?", "Yes, we upgrade compatible laptop RAM and NVMe/SATA SSDs while you wait or within the same day."),
    ("Do you sell thermal paste and cooling fans?", "Yes, we stock thermal paste, PWM case fans, air coolers, and AIO liquid coolers in store."),
    ("Do you fix cracked laptop screens?", "Yes, we replace damaged LCD and IPS laptop panels once we confirm the exact panel model number."),
    ("Do you offer rush repair service?", "Yes, priority same-day rush service is available for an extra $40 when parts are in stock."),
    ("Can I book a repair appointment in advance?", "Yes, you can reserve a diagnostic or build slot by phone or through our website."),
    ("Do you clean dusty PCs and replace thermal paste?", "Yes, full internal dust cleaning and fresh thermal paste application costs $50."),
    ("Do you sell prebuilt office desktops?", "Yes, we carry reliable prebuilt office mini-PCs and tower desktops with manufacturer warranties."),
    ("What payment methods do you accept?", "We accept cash, major credit and debit cards, contactless payments, and bank transfers."),
    ("Do you offer student discounts?", "Students with a valid student ID get 10% off repair labor and diagnostic fees."),
    ("Can you help me choose compatible PC parts?", "Yes, our technicians check motherboard, PSU wattage, cooler clearance, and RAM compatibility before you buy."),
    ("Do you repair laptop charging ports or DC jacks?", "Yes, we replace loose or broken DC power jacks and USB-C charging ports."),
    ("Do you sell mechanical keyboards and mice?", "Yes, we stock wired and wireless mechanical keyboards, gaming mice, mousepads, and headsets."),
    ("What happens if a PC cannot be repaired?", "If a device is beyond economical repair, we explain the fault clearly and only charge the diagnostic fee if applicable."),
    ("Do you install antivirus and remove malware?", "Yes, we perform malware cleanup, security hardening, and antivirus setup for $50."),
    ("Do you sell power supplies (PSUs)?", "Yes, we carry 80+ Bronze, Gold, and Platinum modular and non-modular power supplies."),
    ("Can you clone my old drive to a new SSD?", "Yes, we clone your existing OS and files onto a new SSD so you keep your setup."),
    ("Do you assemble parts bought from other stores?", "Yes, we can build using customer-supplied parts after inspecting them for compatibility and damage."),
    ("How do I check my repair ticket status?", "You can check your ticket status using your repair receipt number on our website or by calling the front desk."),
    ("Do you sell monitors and monitor arms?", "Yes, we stock IPS and high-refresh gaming monitors along with desk clamp monitor mounts."),
    ("Do you offer business IT maintenance contracts?", "Yes, we offer monthly maintenance plans for small offices covering workstations, backups, and network gear."),
    ("Can you fix a laptop that will not turn on?", "Yes, we troubleshoot no-power faults including bad adapters, batteries, shorts, and motherboard power rails."),
    ("Do you sell Wi-Fi adapters and Ethernet cables?", "Yes, we stock PCIe Wi-Fi cards, USB Wi-Fi adapters, Cat6 Ethernet cables, and switches."),
]

assert len(qa_pairs) >= 30, f"Dataset must have at least 30 pairs, got {len(qa_pairs)}"

def format_prompt(question, answer=None):
    messages = [
        {"role": "system", "content": "You are a helpful assistant for ByteCraft Computer Shop. Answer concisely and accurately."},
        {"role": "user", "content": question},
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=(answer is None),
    )

train_dataset = Dataset.from_list([{"text": format_prompt(q, a)} for q, a in qa_pairs])

def generate_answer(model, question, max_new_tokens=90):
    model.eval()
    prompt = format_prompt(question, answer=None)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

eval_questions = [
    ("SEEN", "What are your store opening hours?"),
    ("SEEN", "What is your custom PC assembly fee?"),
    ("SEEN", "Do you offer student discounts?"),
    ("UNSEEN", "Are you open on Sundays?"),
    ("UNSEEN", "How much is the student discount on repair labor?"),
    ("UNSEEN", "Can you build a custom gaming PC and install Windows on it?"),
    ("UNSEEN", "Do you offer liquid nitrogen overclocking?"),
]


print("Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float32,
).to(device)

print("\n=== STEP 7: BASE MODEL RESPONSES ===")
base_results = {}
for tag, q in eval_questions:
    ans = generate_answer(base_model, q)
    base_results[(tag, q)] = ans
    print(f"[{tag}] Q: {q}\nA: {ans}\n")


lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

peft_model = get_peft_model(base_model, lora_config)
peft_model.print_trainable_parameters()


output_dir = os.path.expanduser("~/Desktop/pusl3205-lab4/bytecraft-qwen-lora")

training_args = SFTConfig(
    output_dir=output_dir,
    dataset_text_field="text",
    max_length=256,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    num_train_epochs=5,
    learning_rate=2e-4,
    fp16=False,
    bf16=False,
    use_mps_device=(device.type == "mps"),
    logging_steps=4,
    save_strategy="no",
    report_to="none",
)

trainer = SFTTrainer(
    model=peft_model,
    processing_class=tokenizer,
    train_dataset=train_dataset,
    args=training_args,
)

print("\nStarting LoRA fine-tuning...")
trainer.train()


log_lines = [
    f"Device: {gpu_info}",
    f"Base Model: {MODEL_NAME}",
    f"Dataset Size: {len(qa_pairs)} Q&A pairs",
    "=" * 60,
]

print("\n=== STEP 8: FINE-TUNED vs BASE MODEL COMPARISON ===")
for tag, q in eval_questions:
    ft_ans = generate_answer(peft_model, q)
    block = (
        f"[{tag}] Q: {q}\n"
        f"  Base Model      : {base_results[(tag, q)]}\n"
        f"  Fine-Tuned Model: {ft_ans}\n"
    )
    print(block)
    log_lines.append(block)

adapter_path = os.path.join(output_dir, "final_adapter")
peft_model.save_pretrained(adapter_path)
tokenizer.save_pretrained(adapter_path)

results_file = os.path.expanduser("~/Desktop/pusl3205-lab4/evaluation_results.txt")
with open(results_file, "w") as f:
    f.write("\n".join(log_lines))

print(f"Saved LoRA adapter to: {adapter_path}")
print(f"Saved comparison output to: {results_file}")
