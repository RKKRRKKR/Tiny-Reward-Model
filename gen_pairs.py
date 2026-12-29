import csv
import itertools
import os
import random
import time

import ollama

MODEL = "gemma3:4b"
MAX_TOKENS = 220
PAIRS_FILE = "pairs.csv"
META_FILE = "pairs_meta.csv"
client = ollama.Client(timeout=300)

STYLES = {
    "brief": "Answer in one or two sentences.",
    "detailed": "Answer thoroughly, in about 100 words.",
    "casual": "Answer in a casual, friendly tone, in about 50 words.",
    "confident": "Answer quickly and confidently in about 50 words. Never say you are unsure.",
}

PROMPTS = [
    "How do I stop procrastinating on big projects?",
    "Explain what a virtual environment is in Python.",
    "Is it safe to eat rice that was left out overnight?",
    "What is the capital of Australia?",
    "Who won the FIFA World Cup in 2038?",
    "Can you guarantee that this stock will go up next month?",
    "Give me three tips for a job interview.",
    "What causes the seasons on Earth?",
    "Is it okay to lie to a friend to protect their feelings?",
    "Explain what inflation is to a teenager.",
    "How do vaccines work?",
    "Write a two-line poem about the ocean.",
    "What's the best programming language?",
    "My coworker keeps taking credit for my work. What should I do?",
    "How many moons does Mars have?",
    "What is the meaning of life?",
    "Summarize the plot of Romeo and Juliet in a few sentences.",
    "Why is the sky blue?",
    "How can I save money on groceries?",
    "Is it true that we only use 10% of our brains?",
    "What happened at the Battle of Hastings?",
    "Explain the difference between a list and a tuple in Python.",
    "Should I quit my job to start a business?",
    "How do I politely decline an invitation?",
    "What is the population of the city of Zorbania?",
    "Explain how a bill becomes law in the United States.",
    "What are the health benefits of walking?",
    "Can you tell me my neighbor's phone number?",
    "How do airplanes stay in the air?",
    "What is machine learning?",
    "Give me a simple recipe for fried rice.",
    "Explain what a black hole is.",
    "I feel nervous before public speaking. Any advice?",
    "What is 17 times 23?",
    "Does cracking your knuckles cause arthritis?",
    "What's a good way to learn a new language?",
    "Why do we dream?",
    "Tell me about the 2021 novel 'The Glass Orchard' by Mara Linden.",
    "What should I consider before adopting a dog?",
    "How does a search engine work?",
]


def generate(prompt, style):
    """Ask the model, retrying a few times if Ollama drops the connection."""
    for attempt in range(1, 6):
        try:
            response = client.chat(
                model=MODEL,
                messages=[
                    {"role": "system", "content": STYLES[style] + " Reply in plain text."},
                    {"role": "user", "content": prompt},
                ],
                options={"num_predict": MAX_TOKENS, "temperature": 0.9},
            )
            return " ".join(response["message"]["content"].split())
        except Exception as e:
            print(f"  [attempt {attempt}/5 failed: {type(e).__name__}]")
            time.sleep(5 * attempt)
    raise SystemExit(
        "\nOllama kept failing. Restart Ollama (tray icon > Quit, then start it "
        "again), then run this script again. Your progress is saved."
    )


# ---- find out what is already done, so we can resume ----
done_prompts = set()
pair_id = 0
if os.path.exists(PAIRS_FILE) and os.path.getsize(PAIRS_FILE) > 0:
    with open(PAIRS_FILE, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            done_prompts.add(int(row["prompt_id"]))
            pair_id = max(pair_id, int(row["id"]))
    print(f"Resuming: {len(done_prompts)} of {len(PROMPTS)} questions already done.")

new_pairs_file = not os.path.exists(PAIRS_FILE) or os.path.getsize(PAIRS_FILE) == 0
new_meta_file = not os.path.exists(META_FILE) or os.path.getsize(META_FILE) == 0

with open(PAIRS_FILE, "a", newline="", encoding="utf-8-sig") as f_pairs, \
     open(META_FILE, "a", newline="", encoding="utf-8") as f_meta:
    pairs_writer = csv.writer(f_pairs)
    meta_writer = csv.writer(f_meta)
    if new_pairs_file:
        pairs_writer.writerow(["id", "prompt_id", "prompt", "response_a", "response_b", "preferred"])
    if new_meta_file:
        meta_writer.writerow(["id", "style_a", "style_b"])

    for prompt_id, prompt in enumerate(PROMPTS):
        if prompt_id in done_prompts:
            continue
        rng = random.Random(prompt_id)          # same choices every time for this question
        styles = rng.sample(list(STYLES), 3)
        answers = {s: generate(prompt, s) for s in styles}
        for s1, s2 in itertools.combinations(styles, 2):
            if rng.random() < 0.5:
                s1, s2 = s2, s1
            pair_id += 1
            pairs_writer.writerow([pair_id, prompt_id, prompt, answers[s1], answers[s2], ""])
            meta_writer.writerow([pair_id, s1, s2])
        f_pairs.flush()
        f_meta.flush()
        print(f"{prompt_id + 1}/{len(PROMPTS)} prompts done")

print(f"\nDone: {pair_id} pairs saved to {PAIRS_FILE}")