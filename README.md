# Lab 04 — Reinforcement Learning for LLMs: Python code generation (MBPP)
**Students:**
- Student 1: Kadri Rim
- Student 2: Habita Lina
  
**Course:** GenAI ING5 — Faculty of NTIC, Kasdi Merbah University, Ouargla (2026/2027)

Fine-tuning a small language model with **GRPO** (reinforcement learning) so that it writes Python functions from a short description, then serving it in a Streamlit web app.

- **Model on the Hugging Face Hub:** https://huggingface.co/rimakd-ai/qwen2.5-1.5b-mbpp-grpo
- **Demo video (1 min):** https://drive.google.com/file/d/1-GPhsE2uKhpp9y8L_dR-gFNAPlQ89osJ/view?usp=sharing
- **Executed notebook:** `lab04_grpo_mbpp.ipynb`

## Task
The user describes what a function should do (e.g. *"Write a function to find the largest number in a list."*) and the model writes it.

- **Base model:** `Qwen2.5-1.5B-Instruct` (4-bit, LoRA adapters, Unsloth + TRL `GRPOTrainer`)
- **Dataset:** MBPP (full). Official splits, prompts longer than 384 tokens removed.
  - train: 384 · validation: 90 · test: 499
- **Reward function (unchanged from the lab statement):** number of unit tests passed / total number of tests. The generated code runs in a subprocess with a 5 s time limit.

## Results (before / after)

| Model | Validation reward | Test reward | Test: all tests passed (%) |
|---|---|---|---|
| Base model (before) | 0.4148 | 0.4529 | 38.9 |
| After GRPO | **0.5000** | **0.5030** | **42.5** |

The test set was evaluated once with the final model. The improvement is moderate (about +5 points of test reward) and comes from a short run (300 steps) on a free Colab T4 GPU. The per-step training reward is noisy because each batch holds only 8 problems, so the evaluation numbers above are the reliable measure.

### Experiment log (one hyperparameter changed at a time, 100 steps each, validation reward)

| Run | Changed hyperparameter | Validation reward |
|---|---|---|
| E0_baseline (lr=5e-6, generations=8, beta=0, LoRA r=16) | — | 0.4630 |
| E_lr_1e-05 | learning rate = 1e-5 | 0.4741 |
| E_lr_2e-06 | learning rate = 2e-6 | 0.4296 |
| E_num_generations_4 | generations per prompt = 4 | 0.4370 |
| E_beta_0.04 | KL beta = 0.04 | **0.4852** |
| E_lora_r_32 | LoRA rank = 32 | 0.4852 |

Best setup: `lr=1e-5, num_generations=8, beta=0.04, lora_r=16`, then trained for 300 steps. The validation set has only 90 problems, so small differences between runs are not significant.

Files: `experiments_log.csv`, `results_table.csv`, `reward_curves.png`.

## Five examples (test set, includes failures)

**1. `find_Volume` — reward 1.00 (pass)**
```python
def find_Volume(base, height, length):
    return base * height * length / 2
```

**2. `square_perimeter` — reward 1.00 (pass)**
```python
def square_perimeter(side_length):
    return 4 * side_length
```

**3. `remove_dirty_chars` — reward 1.00 (pass)**
```python
def remove_dirty_chars(str1, str2):
    return ''.join(char for char in str1 if char not in str2)
```

**4. `remove_Occ` — reward 0.67 (partial failure)**
```python
def remove_Occ(s, ch):
    s = s.replace(ch, '', 1)
    index = len(s) - 1
    while index >= 0 and s[index] == ch:
        index -= 1
    if index < 0:
        return ""
    else:
        return s[:index+1]
```
Why it fails: the last occurrence is only removed when the character is the last character of the string. For `remove_Occ("hello","l")` it returns `"helo"` instead of `"heo"` (it should look for the last occurrence anywhere, e.g. with `rfind`).

**5. `sort_matrix` — reward 0.00 (failure)**
```python
def sort_matrix(matrix):
    return [[row[i] for i in range(len(row))] for row in sorted(zip(*matrix), key=sum)]
```
Why it fails: `zip(*matrix)` transposes the matrix, so it sorts columns instead of rows. The correct answer is `sorted(matrix, key=sum)`.

## Web app
A Streamlit app that loads the trained model from the Hub, generates code from a description, and runs the example test you provide (shows pass / fail). It uses only the model trained in this lab, with no external API.

### How to run
```bash
git clone https://github.com/rimakd/lab04-grpo-mbpp.git
cd lab04-grpo-mbpp
pip install -r requirements.txt
streamlit run app.py
```
The first generation downloads the model (about 3 GB) from the Hub. A GPU is recommended; on CPU generation is slower. To use another checkpoint: `MODEL_ID=your-user/your-model streamlit run app.py`.

## Repository content
- `lab04_grpo_mbpp.ipynb` — executed notebook (data splits, reward, experiments, final training, evaluation, upload)
- `app.py`, `requirements.txt`, `.streamlit/config.toml` — web app
- `experiments_log.csv`, `results_table.csv`, `reward_curves.png` — results
