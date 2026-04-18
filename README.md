# 🐉 Reinforcement Learning on Game of Thrones World using CPT and DPO

This project implements a specialized **RLHF (Reinforcement Learning from Human Feedback)** pipeline for **Qwen 3.5 (9B)** to transform it into a "DeepLore Archive." It uses a hybrid approach of Continued Pre-Training (CPT) and Direct Preference Optimization (DPO) to create an AI that possesses deep knowledge of the *A Song of Ice and Fire* universe while maintaining strict "world-amnesia" concerning our reality.

## 🎯 Project Goal
The objective is to demonstrate **advanced grounding through Reinforcement Learning techniques**. Unlike standard RAG or SFT, this model:
1.  Internalizes world-lore directly into its weights during Phase 1 (CPT).
2.  Uses **Preference Optimization (DPO)** during Phase 2 to strictly align its behavior with a Westerosi persona—learning to **prefer** lore-grounded responses over shallow or out-of-world alternatives.

**Key Feature:** The model denies the existence of Earth, modern technology, and the 21st century, responding only as a repository of the Seven Kingdoms.

---

## 🏗️ Technical Architecture

The architecture uses a sophisticated **two-phase adaptation strategy** using the [Unsloth](https://github.com/unslothai/unsloth) library for memory-efficient training.

### Phase 1: Continued Pre-Training (CPT)
*   **Purpose:** Deep Knowledge Acquisition.
*   **Process:** We train the model on raw text data (The Books). This "bruises" the base weights of the model, forcing it to learn specialized vocabulary, noble lineages, and historical chronologies that don't exist in its original training set.
*   **Configuration:** 
    *   **LoRA Rank (r):** 128 (Higher rank allows for more "knowledge rewrite").
    *   **Packing:** Enabled (Packing multiple sentences into a single 4096-seq length for maximum efficiency).
    *   **Learning Rate:** 2e-4.

### Phase 2: Direct Preference Optimization (DPO / RLHF)
*   **Purpose:** Persona Alignment via Preference Learning.
*   **Process:** This is the reinforcement learning stage where the model is presented with pairs of responses. It learns to maximize the likelihood of the **chosen** (in-character) response vs the **rejected** (OOD) response.
*   **Why RLHF via DPO?** DPO (Direct Preference Optimization) is a stable, offline RLHF method that achieves the same goals as traditional PPO-based reinforcement learning without the complexity of training a separate Reward Model.
*   **The "Amnesia" Protocol:** The preference dataset handles "Out-of-Distribution" queries (e.g., "What is a computer?") by rewarding the model for expressing confusion/refusal and penalizing it for referencing the modern world.
*   **Configuration:**
    *   **Learning Rate:** 5e-7.
    *   **Beta (β):** 0.1 (KL divergence control).
    *   **Epochs:** 1 (Optimized for preference convergence).
    *   **Template:** `ChatML`.

---

## 🛠️ Tech Stack
*   **Base Model:** `Qwen/Qwen3.5-9B-Base`
*   **RLHF Framework:** HuggingFace `trl` (`DPOTrainer`, `DPOConfig`)
*   **Optimization:** Unsloth (4-bit quantization, LoRA/RS-LoRA)
*   **Hardware Efficiency:** Memory-efficient gradient checkpointing and 8-bit Adam optimizer.

## 🚀 How to Run

1.  **Prepare Data:**
    *   Place `.txt` lore files in `./Books_GoT/`
    *   Place `.json` preference triplets (`prompt`, `chosen`, `rejected`) in `./DPOQueries_GoT/`
2.  **Environment:**
    ```bash
    pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
    pip install --no-deps "xformers<0.0.27" "trl<0.9.0" peft accelerate bitsandbytes
    ```
3.  **Train:**
    ```bash
    python train_got.py
    ```

### 🛡️ Fault Tolerance & Resuming
The pipeline is designed with robust error handling for long-running training sessions:
*   **Automatic Checkpointing:** The script saves progress every 100 steps and keeps the 2 most recent checkpoints.
*   **Resume Capability:** If the process is interrupted, re-running `python train_got.py` will automatically detect the latest checkpoint in the `outputs_` directories and resume from where it left off.

## 📂 Project Structure
*   `train_got.py`: The main two-phase training script (CPT + DPO).
*   `DPOQueries_GoT/`: Directory for RLHF preference triplets.
*   `queries_got.json`: Sample DPO preference data for structural demonstration. 
*   `Books_GoT/`: Directory for CPT raw text.
*   `got_qwen_final/`: Directory where the final LoRA adapters are saved.

---

> [!NOTE]  
> This project is designed for educational purposes to showcase how LLMs can be adapted to niche domains with strict knowledge constraints via **RLHF (DPO)**.
