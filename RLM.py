import os
import sys
import re
import io
import textwrap
import time
from groq import Groq
from dotenv import load_dotenv
from pandas import read_csv

load_dotenv()

# ── Load dataset ──────────────────────────────────────────────────────────────
df = read_csv("ultimate_student_productivity_dataset_5000.csv")
context_size = len(df[0:1000].to_numpy().tobytes())
print(f"[RLM] Dataset loaded — {len(df)} rows × {len(df.columns)} cols | raw bytes: {context_size:,}")

# ── Groq client ───────────────────────────────────────────────────────────────
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# ── Code execution with captured stdout ───────────────────────────────────────
def execute_code(code: str, namespace: dict) -> str:
    """
    Run `code` inside `namespace` and return everything printed to stdout.
    Variables created survive in `namespace` for future steps.
    """
    stdout_capture = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = stdout_capture
    try:
        compiled = compile(textwrap.dedent(code), "<rlm_step>", "exec")
        exec(compiled, namespace)
    except Exception as exc:
        sys.stdout = old_stdout
        return f"[ERROR] {type(exc).__name__}: {exc}"
    finally:
        sys.stdout = old_stdout
    return stdout_capture.getvalue().strip() or "(no output)"


# ── Recursive sub-analysis helper ─────────────────────────────────────────────
def recursive_llm(sub_query: str, sub_context) -> str:
    """Recursively ask the RLM about a smaller slice of context."""
    print(f"  [recursive_llm] sub-query: {sub_query!r}")
    return run_rlm(
        user_query=sub_query,
        dataframe=sub_context,
        max_steps=10,
        depth=1,
    )


# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """\
You are a Recursive Language Model (RLM) operating inside a Python REPL loop.

## Environment
- `context`  : pandas DataFrame (the dataset to analyse)
- `query`    : str — the user's question
- `re`       : regex module (already imported)
- `recursive_llm(sub_query, sub_context)` -> str  — analyse a sub-slice recursively

## Rules — READ CAREFULLY
1. **One step at a time.** Each reply must contain exactly ONE fenced Python code
   block (```python ... ```). Do not write prose explanations before finding answers.
2. **Explore first.** You cannot see the data directly — write code to inspect it.
   Good first steps: `print(context.head())`, `print(context.dtypes)`,
   `print(context.describe())`, `print(context.columns.tolist())`.
3. **Use the output.** After each step you will receive the printed output.
   Use it to decide your next step.
4. **Never fabricate.** Do NOT guess or make up numbers. Every claim must come
   from code you ran and output you received.
5. **Signal completion.** When you have enough evidence, end with a plain-text
   reply (no code block) that starts with:
       FINAL: <your concise, evidence-based answer here>

## Output contract
- If you want to run code -> wrap it in ```python ... ``` (one block, nothing else).
- If you are done        -> write `FINAL: ...` (no code block).
"""


# ── Main RLM loop ─────────────────────────────────────────────────────────────
def run_rlm(
    user_query: str,
    dataframe,
    max_steps: int = 20,
    depth: int = 0,
) -> str:
    indent = "  " * depth
    print(f"\n{indent}{'='*60}")
    print(f"{indent}[RLM depth={depth}] Query: {user_query!r}")
    print(f"{indent}{'='*60}")

    # Persistent namespace shared across all steps of this RLM instance
    exec_namespace: dict = {
        "context": dataframe,
        "query": user_query,
        "re": re,
        "recursive_llm": recursive_llm,
    }

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query},
    ]

    for step in range(1, max_steps + 1):
        print(f"\n{indent}-- Step {step} ------------------------------------------")

        # Ask the model
        response = client.chat.completions.create(
            messages=messages,
            model="llama-3.3-70b-versatile",
            temperature=0.2,
        )
        assistant_text = response.choices[0].message.content.strip()
        messages.append({"role": "assistant", "content": assistant_text})

        print(f"{indent}[Model]\n{assistant_text}\n")

        # ── FINAL answer? ────────────────────────────────────────────────────
        if assistant_text.upper().startswith("FINAL:"):
            answer = assistant_text[len("FINAL:"):].strip()
            print(f"{indent}[RLM] Final answer reached after {step} step(s).")
            return answer

        # ── Extract code block ───────────────────────────────────────────────
        code_match = re.search(r"```python\s*(.*?)```", assistant_text, re.DOTALL)
        if not code_match:
            nudge = (
                "Your reply contained neither a ```python``` code block nor a "
                "`FINAL:` answer. Please either write code to explore the data "
                "or provide your final answer prefixed with `FINAL:`."
            )
            print(f"{indent}[RLM] No code block found — nudging model.")
            messages.append({"role": "user", "content": nudge})
            continue

        code = code_match.group(1)
        print(f"{indent}[Executing code]\n{textwrap.indent(code, indent + '  ')}")

        # ── Run the code ─────────────────────────────────────────────────────
        output = execute_code(code, exec_namespace)
        print(f"{indent}[Output]\n{textwrap.indent(output, indent + '  ')}")

        # Feed output back as a user turn
        messages.append({
            "role": "user",
            "content": f"Code output:\n```\n{output}\n```\nContinue your analysis."
        })
        time.sleep(0.5)  # slight delay to mimic thinking time

    return "[RLM] Max steps reached without a final answer."


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    user_query = (
        "Analyse the dataframe and surface the most interesting insights. Just do simple analysis"
    )

    final_answer = run_rlm(
        user_query=user_query,
        dataframe=df,
        max_steps=20,
    )

    print("\n" + "=" * 60)
    print("FINAL ANSWER")
    print("=" * 60)
    print(final_answer)