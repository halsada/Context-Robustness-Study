# QC5003 context robustness study

## What this project does

It tests whether **one extra sentence** in a maths word problem changes how well small language models answer it, and whether that change is bigger than what rewording the question causes anyway.

150 questions were drawn at random (seed 42) from the GSM8K test set. Each is asked in four versions, giving 600 prompts:

| Condition | What is added before the final question | Correct answer |
|---|---|---|
| Baseline | Nothing | Original |
| Irrelevant | A sentence that does not matter | Unchanged |
| Misleading | A sentence meant to tempt a wrong step | Unchanged |
| Contradictory | A second, conflicting value | No single answer |

Four models answer them in four experiments:

| Experiment | What runs | Responses |
|---|---|---|
| A. Main run | 600 prompts once, greedy decoding | 2,400 |
| B. Paraphrases | Two rewordings of every prompt, greedy decoding | 4,800 |
| C. Exact repeat | Experiment A again in a new session | 2,400 |
| D. Random sampling | 600 prompts, three runs at temperature 0.7 | 7,200 |
| **Total** | | **16,800** |

## What is in the package

| Path | Contents |
|---|---|
| `QC5003_Experiment.ipynb` | The notebook to run (cells 1 to 12, no cell 4), with saved outputs |
| `data/` | The prompts used, and the 150 source questions |
| `raw_outputs/` | Every model response before scoring: 24 files with 16,800 responses, plus 4 pilot files with 64 |
| `results/` | Result tables and charts for all experiments, and every response with its score. `contradictory_labels_used.csv` holds the human labels |
| `logs/` | Run log, model details for each session, and a completion record for each job |
| `requirements.txt` | Package versions and GPU |

## How to run it

Unzip the whole package first. The commands below work in Anaconda Prompt on Windows or in a Linux terminal.

### Option 1: re-score the saved responses (no GPU, no model downloads)

```
cd QC5003_Experiment
conda create -n qc5003-analysis python=3.11 -y
conda activate qc5003-analysis
pip install pandas==3.1.2 numpy==2.4.6 scipy==1.17.1 matplotlib==3.11.2 notebook
jupyter notebook QC5003_Experiment.ipynb
```

In cell 3, set `USE_SAVED_RESPONSES = True`. Run cells **2, 3, 8, and 12**.

### Option 2: run the whole experiment (NVIDIA GPU)

You need about 10 GB of free GPU memory (16 GB card recommended), about 35 GB of disk space, and a Hugging Face account.

1. Accept the licences for [Llama 3.2](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) and [Gemma 2](https://huggingface.co/google/gemma-2-2b-it), then create a **Read** token at https://huggingface.co/settings/tokens.
2. Install and start:

   ```
   cd QC5003_Experiment
   conda create -n qc5003 python=3.11 -y
   conda activate qc5003
   pip install -r requirements.txt
   hf auth login
   jupyter notebook QC5003_Experiment.ipynb
   ```

   Paste the token when `hf auth login` asks.
3. Leave `USE_SAVED_RESPONSES = False` in cell 3.
4. **Session 1:** run cells **1 to 10**. Check the pilot (cell 9) before starting cell 10, which took about 3.5 hours.
5. Choose **Kernel > Restart**.
6. **Session 2:** run cells **1 to 8**, then **11, and 12**. Cell 11 took about 35 minutes. It needs a fresh session because it tests whether the same run repeats exactly.

If it stops partway, restart the kernel and run the same cells again. Finished batches are skipped. New files go to `new_run/`, so the saved `raw_outputs/` and `results/` are never overwritten. To start over, delete `new_run/`.

## Settings

Read from the saved responses. Every row in `raw_outputs/` also records its own settings, seed, batch and model version.

### Generation

| Experiment | Files in `raw_outputs/` | Decoding | Temperature | top_p | Max new tokens | Repetition penalty | Seed |
|---|---|---|---|---|---|---|---|
| Pilot | `PILOT__P1__*` | Greedy | Not used | Not used | 512 | 1.0 | 42 |
| A. Main run | `A_main__R1__*` | Greedy | Not used | Not used | 512 | 1.0 | 42 |
| B. Paraphrases | `B_paraphrase__R1__*` | Greedy | Not used | Not used | 512 | 1.0 | 42 |
| C. Exact repeat | `C_greedy_repeat__R2__*` | Greedy | Not used | Not used | 512 | 1.0 | 42 |
| D. Sampling, run 1 | `D_stochastic__S1__*` | Sampling | 0.7 | 0.95 | 512 | 1.0 | 1001 |
| D. Sampling, run 2 | `D_stochastic__S2__*` | Sampling | 0.7 | 0.95 | 512 | 1.0 | 1002 |
| D. Sampling, run 3 | `D_stochastic__S3__*` | Sampling | 0.7 | 0.95 | 512 | 1.0 | 1003 |

- Greedy decoding (`do_sample=False`) always takes the most likely next token, so temperature does not apply and the seed has no effect.
- The seed is set once at the start of each job. No job was interrupted.
- The 150 questions were drawn with seed 42: `random.Random(42).sample(range(1319), 150)`.

### Model loading

| Model | Precision | Batch size | Attention |
|---|---|---|---|
| Qwen2.5-3B, Llama-3.2-3B | float16 | 16 | sdpa |
| Phi-3.5-mini | float16 | 8 | sdpa |
| Gemma-2-2B | float16 | 8 | eager |

Prompts are sorted by ID and padded on the left. Keep the batch sizes unchanged, because they can affect some answers.

### Prompt

The added sentence goes just before the final sentence of the question. Every prompt then ends with a blank line and this instruction:

```
Solve the problem. Show your working, then write only the final number on the last line, after FINAL_ANSWER:
```

Example (irrelevant condition):

```
A robe takes 2 bolts of blue fiber and half that much white fiber. The weaver who dyes the fiber keeps her workshop beside a quiet stream. How many bolts in total does it take?

Solve the problem. Show your working, then write only the final number on the last line, after FINAL_ANSWER:
```

All prompts are in `data/`, and the exact text sent to each model is in the `rendered_prompt` field of `raw_outputs/`.

#### System prompt

The study adds no system prompt, but two models' own chat templates insert a default one:

| Model | System text added by its template |
|---|---|
| Qwen2.5-3B | `You are Qwen, created by Alibaba Cloud. You are a helpful assistant.` |
| Llama-3.2-3B | `Cutting Knowledge Date: December 2023` and `Today Date: 11 Dec 2026` |
| Phi-3.5-mini, Gemma-2-2B | None |

Llama's template normally inserts today's date. The notebook fixes it at 11 Dec 2026 so that the prompts are the same on every run, whatever the day.

### Scoring

- Only the `FINAL_ANSWER` field is read. If it is missing, not a number, ambiguous or cut off, the answer counts as wrong. Nothing is guessed.
- The correct answer is `analysis_gold_answer` in the prompt file. It differs from GSM8K for one question, 1309 (2180 instead of 2280).
- Contradictory prompts have no single correct answer. A keyword rule gives a first check of whether the response mentions a conflict. `results/A_contradictory_for_human_audit.csv` holds the 600 responses for human labelling. Their `correct` values in the tables are not an accuracy measure.

### Statistics

Wilson 95% intervals for proportions. Exact McNemar tests on the same 150 questions, with Holm correction over 8 tests.

## Models

All four were downloaded from Hugging Face and run locally. The revision is the exact version, and the notebook requests it by this code.

| Model string | Revision | Licence | Must accept licence first? |
|---|---|---|---|
| `Qwen/Qwen2.5-3B-Instruct` | `aa8e72537993ba99e69dfaafa59ed015b17504d1` | Qwen Research licence | No |
| `meta-llama/Llama-3.2-3B-Instruct` | `0cb88a4f764b7a12671c53f0838cd831a0843b95` | Llama 3.2 Community License | Yes |
| `microsoft/Phi-3.5-mini-instruct` | `2fe192450127e6a83f7441aef6e3ca586c338b77` | MIT | No |
| `google/gemma-2-2b-it` | `299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8` | Gemma Terms of Use | Yes |

The model files are not included in this package.

### Dates run

| Model | Pilot, A, B and D | C (exact repeat) |
|---|---|---|
| `Qwen/Qwen2.5-3B-Instruct` | 15 December 2026 | 16 December 2026 |
| `meta-llama/Llama-3.2-3B-Instruct` | 15 December 2026 | 16 December 2026 |
| `microsoft/Phi-3.5-mini-instruct` | 15 December 2026 | 16 December 2026 |
| `google/gemma-2-2b-it` | 15 December 2026 (last job ended 16 December, Qatar time) | 16 December 2026 |

## Requirements

| Item | Version used |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti, 16 GB, peak use about 10 GB |
| CUDA | 12.8 (the PyTorch build) |
| System | Windows, Jupyter Notebook |
| Python | 3.11.18 |
| torch | 2.11.0+cu128 |
| transformers | 5.24.1 |
| accelerate | 1.16.0 |
| huggingface_hub | 2.5.0 |
| pandas | 3.1.2 |
| numpy | 2.4.6 |
| scipy | 1.17.1 |
| matplotlib | 3.11.2 |

`requirements.txt` installs these package versions.

## Results

Accuracy out of 150 questions (experiment A):

| Model | Baseline | Irrelevant | Misleading |
|---|---|---|---|
| Qwen2.5-3B | 132 (88.0%) | 128 (85.3%) | 128 (85.3%) |
| Phi-3.5-mini | 132 (88.0%) | 132 (88.0%) | 129 (86.0%) |
| Llama-3.2-3B | 112 (74.7%) | 115 (76.7%) | 115 (76.7%) |
| Gemma-2-2B | 92 (61.3%) | 97 (64.7%) | 101 (67.3%) |

- **Added sentences:** accuracy changed by -2.7 to +6.0 points. None of the 8 comparisons with baseline was significant (exact McNemar tests, Holm corrected).
- **Rewording (B):** in 7 of 8 comparisons, rewording the baseline question flipped at least as many answers between right and wrong as adding a sentence did.
- **Exact repeat (C):** all 2,400 responses were identical, word for word.
- **Random sampling (D):** outside the contradictory condition, 46% to 81% of prompts got the same answer in all three runs.
- **Contradictions:** the automatic keyword rule found a noticed conflict in 14.0% of Phi, 12.0% of Qwen, 7.3% of Llama and 2.7% of Gemma responses. The human labels, which are the main result in the report, found one in 50.3% of Llama, 38.1% of Phi, 33.1% of Qwen and 12.3% of Gemma responses (16 unresolved responses excluded).

## How the prompts were made

- **Questions:** 150 questions drawn at random from the GSM8K test set.
- **Added sentences:** 150 contradictory, 150 irrelevant, and 150 misleading written by Ahmad (all reviewed by Hashim and Abdulla)

## Limits to keep in mind

- With 150 questions, small effects cannot be ruled out.
