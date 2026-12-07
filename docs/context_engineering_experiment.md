# Context Engineering Experiment: Full vs. Trimmed vs. Summarized History

## Experiment Setup
Script: [`scripts/context_experiment.py`](../scripts/context_experiment.py)

We simulated a 14-turn multi-turn conversation stored in `InMemoryConversationStore`:
- **Turns 1–6**: Critical architectural constraints (`Postgres 16`, `$25/month` budget, `eu-central-1` region).
- **Turns 7–14**: Follow-up implementation questions (env var naming, JSON logging, healthcheck path, CI migrations).
- **Final Query**: *"Summarize our agreed database, monthly budget, and deployment region."*

Three context-building strategies were compared using `gpt-4o-mini` pricing (`$0.15/1M` input, `$0.60/1M` output):

1. **Full History**: All 14 turns + system prompt + current query (`16` messages).
2. **Trimmed Window**: `apply_history_window(..., max_turns=5)` keeping the system prompt, last 4 turns, and current query (`6` messages).
3. **Summarized + Priority Budget**: `ConversationSummarizer.compress_history(..., keep_recent_turns=4)` + `select_context_by_priority(..., token_budget=180)` (`7` messages).

## Measured Results

| Strategy | Estimated Tokens | Messages Sent | Estimated Answer Cost | Constraints Recalled |
|---|---:|---:|---:|---|
| Full History | 304 | 16 | $0.000043 | 3/3 (`db`, `budget`, `region`) |
| Trimmed Window (last 4 + query) | 122 | 6 | $0.000023 | 0/3 (all lost outside window) |
| Summarized + Priority Budget (180 tok) | 152 | 7 | $0.000027 | 3/3 (`db`, `budget`, `region`) |

*(Note: Summarization itself incurs one background compression call on older turns, amortized across subsequent turns in long conversations.)*

## Observations
1. **Full history preserves facts but scales poorly**: Sending all turns recalled 3/3 constraints, but used 2× the tokens of the summarized strategy (`304` vs `152`). In longer sessions (50+ turns), linear growth increases both cost and latency and risks diluting attention across irrelevant chatter.
2. **Naive sliding windows silently drop early constraints**: Trimming to the last 4 turns cut tokens by 60% (`304` → `122`), but lost all 3 constraints established at the start of the conversation (`0/3` recalled).
3. **Summarization + priority selection achieves both**: Compressing older turns into a `ContextPriority.SUMMARY` block and packing within a `180`-token budget cut prompt size by **50%** (`304` → `152` tokens) while preserving **3/3** constraints and keeping the most recent 4 turns verbatim.

## Explain-Check: Why Is Context Selected, Not Merely Appended?
1. **Models use long context unevenly**: Research and empirical evaluations ("lost in the middle") show LLMs attend most strongly to the beginning (system instructions) and end (recent turns / current query) of a prompt, while facts buried in the middle of long histories are more likely to be missed.
2. **Cost and latency scale with total input tokens**: Appending every turn or retrieved chunk increases input token cost and time-to-first-token on every subsequent call.
3. **Stale, conflicting, and untrusted context**: Appending unconditionally allows outdated decisions, superseded tool outputs, or untrusted user/external text to contradict current instructions. Priority-based selection (`select_context_by_priority`) ensures required system rules, current query, pinned facts, and compressed summaries always beat low-value filler within a hard token budget.
