"""Week 10 warmup: choosing ML, LLMs, and code in pipelines."""

import time


# --- ML vs. LLM in Pipelines ---
# Q1
# The classifier produces a repeatable binary good/skip label and a numeric
# probability from four structured weather measurements. The LLM receives those
# values and writes a short recommendation in natural language. A trained ML model
# fits the fixed numeric prediction because it is fast, consistent, and evaluated
# against labels. An LLM fits the explanation because it can turn several facts into
# readable language. Swapping them would make the decision less reproducible and more
# expensive, while the sklearn classifier cannot generate a useful sentence at all.


# Q2
# 1. Deterministic code should convert "2023-07-04" to a weekday because date
#    libraries calculate one exact answer reliably.
# 2. An LLM should classify seniority in a freeform job posting because the evidence
#    is expressed through varied natural language.
# 3. A trained ML model should predict churn from 15 numeric features because labeled
#    structured examples support a reproducible supervised prediction.
# 4. An LLM can normalize inconsistent city names because it can interpret varied
#    freeform text, though a validated lookup table should check its final output.
# 5. Deterministic code should sum revenue because arithmetic has one exact answer.


# Q3
# Incremental processing handles only records that have not already completed the
# pipeline. It prevents paying for another 365 LLM calls and avoids spending several
# minutes recreating results on every run. Reprocessing could also replace good saved
# summaries with different text or fallbacks, making the database less stable. The
# date check keeps completed records untouched and lets each run focus on new data.


# --- Prompt Design ---
# Q1
TWO_SENTENCE_SYSTEM_PROMPT = (
    "Write exactly two sentences about today's running conditions. "
    "The first sentence must state the model's good-or-skip prediction. "
    "The second sentence must explain the prediction using the supplied weather. "
    "Do not use bullets, headers, or extra sentences."
)

# Validation would need to require exactly two sentences rather than one. It should
# also verify that both are nonempty, the first states the prediction, the second
# includes weather-based reasoning, and no third sentence or heading was added.


# Q2
def call_with_retry(client, messages, max_retries=3):
    """Call a chat completion, retrying failures before returning None."""
    for attempt in range(max_retries):
        try:
            return client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
            )
        except Exception as error:
            print(f"Chat attempt {attempt + 1} failed: {error}")
            if attempt < max_retries - 1:
                time.sleep(2)
    return None


# I would use this around a production API call when transient network errors or rate
# limits should not fail an entire batch immediately. Production code would narrow
# the retryable exception types and add exponential backoff, jitter, and monitoring.


if __name__ == "__main__":
    print("Two-sentence prompt:", TWO_SENTENCE_SYSTEM_PROMPT)
