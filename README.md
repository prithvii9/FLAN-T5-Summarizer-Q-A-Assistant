# 🧠 FLAN-T5 Text Summarizer & Q&A Assistant

This project is a **command-line tool** that leverages the **Google
FLAN-T5** model (small version) for: - Text summarization (in 4--6
bullet points) - Question answering over a local `context.txt` file

It uses **Hugging Face Transformers** for model and tokenizer loading.

------------------------------------------------------------------------

## 🚀 Features

✅ **Interactive CLI** -- Summarization and Q&A options via a
menu-driven interface\
✅ **FLAN-T5 Small** -- Lightweight model (\~80M parameters) for fast
inference\
✅ **Context-Aware QA** -- Answers strictly from `context.txt` (or
returns *Not found*)\
✅ **Natural Output** -- Uses nucleus sampling (top-p) & temperature
control for fluent responses

------------------------------------------------------------------------

## 📂 Project Structure

    .
    ├── FLAN-T5_Summerizer_&_QA_Assistant.py   # Main program
    ├── context.txt                               # Optional file for context-based Q&A
    └── README.md                                 # This documentation

------------------------------------------------------------------------

## 🛠️ Installation

Install dependencies before running the program:

``` bash
pip install transformers torch
```

------------------------------------------------------------------------

## ▶️ Usage

Run the program:

``` bash
python FLAN-T5_Summerizer_&_QA_Assistant.py
```

You will see:

    --------------------------------------------------------------------------------
    ---------------------------- Marvellous FLAN-T5 Model --------------------------
    1. Summarize the data
    2. Question & Answer over local context.txt
    0. Exit
    --------------------------------------------------------------------------------

Choose: - **1** to paste text and get a **bullet-point summary** - **2**
to ask questions based on the contents of `context.txt` - **0** to exit

------------------------------------------------------------------------

## 📌 Functions Overview

  -----------------------------------------------------------------------------------------------
  Function                                              Description
  ----------------------------------------------------- -----------------------------------------
  `Marvellous_run_flan(prompt, max_new_tokens)`         Core function that takes a prompt,
                                                        tokenizes it, generates a response, and
                                                        decodes it back into text.

  `Marvellous_summarize_text(text)`                     Prepares a summarization prompt asking
                                                        for 4--6 bullet points, then calls
                                                        `Marvellous_run_flan`.

  `Marvellous_load_context(path)`                       Loads and returns the entire contents of
                                                        `context.txt`.

  `Marvellous_answer_from_context(question, context)`   Constructs a strict Q&A prompt, ensuring
                                                        answers only use the given context.

  `main()`                                              CLI menu that handles user input,
                                                        summarization, and Q&A.
  -----------------------------------------------------------------------------------------------

------------------------------------------------------------------------

## ⚙️ How It Works (Pipeline)

``` mermaid
flowchart TD
    A[User] --> B{Choose Option}
    B -->|1| C[Input Text for Summarization]
    B -->|2| D[Load context.txt]
    C --> E[Create Summarization Prompt]
    D --> F[Ask Question]
    F --> G[Create QA Prompt]
    E --> H[Tokenize & Generate Response]
    G --> H
    H --> I[Decode & Display Output]
```

------------------------------------------------------------------------

## 🧠 Model Details

-   **FLAN-T5 Small**
    -   Fine-tuned instruction-based T5 model by Google.
    -   80M parameters (fast & lightweight).
    -   Supports summarization, reasoning, and Q&A.

Generation uses: - **Top-p nucleus sampling** (top 90% probability
mass) - **Temperature = 0.7** (more diverse output) - **Max tokens:**
128 (160 for summarization)

------------------------------------------------------------------------

## 📖 Example

### Example 1 -- Summarization

**Input:**

    Artificial Intelligence (AI) is a field of computer science focused on building machines that can perform tasks that typically require human intelligence.
    These include learning, reasoning, problem-solving, perception, and natural language understanding.

**Output:**

    • AI is a field of computer science focused on intelligent machines
    • Performs tasks requiring human-like intelligence
    • Includes learning, reasoning, and problem-solving
    • Involves perception and natural language understanding

### Example 2 -- Q&A (with context.txt)

If `context.txt` contains:

    Python is an interpreted, high-level programming language known for its readability.

**Question:** `What is Python?`\
**Answer:**
`Python is an interpreted, high-level programming language known for its readability.`

------------------------------------------------------------------------

## 🔑 Notes

-   Make sure `context.txt` exists if you use the Q&A option.
-   Handles missing/empty context gracefully.
-   Designed for local use (no API key required).

------------------------------------------------------------------------

## 👤 Author

Developed by **Prithviraj Chavan**.
