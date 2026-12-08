## Project 1: LLM Gateway
Goal: one reusable layer every later project calls. It teaches provider integration, reliability and the agent loop from first principles.
Step 1.1: Define the contract
• Build: Pydantic models for a request (messages, model, limits), a response (text, token usage, latency, provider, model) and one interface that every provider adapter implements.
• Learn and understand: message roles (system, user, assistant); why an adapter layer isolates your business logic from vendor changes.
• Explain-check: why should application code never call a provider SDK directly?

Step 1.2: First hosted adapter and secrets
• Build: an adapter for one hosted provider, with the key read from environment variables and a settings model. Verify the key never appears in Git or logs.
• Learn and understand: pricing models (input vs output tokens), rate limits, secret handling.

Step 1.3: Local and mock adapters
• Build: an Ollama adapter and a mock adapter that returns scripted responses. Write contract tests that run the same assertions against every adapter.
• Learn and understand: open-weight vs hosted trade-offs (cost, privacy, quality, speed); why tests must never call live APIs.
• Explain-check: when would you choose a local model over a hosted one?

Step 1.4: Structured outputs
• Build: a function that asks for JSON matching a Pydantic schema, validates it, and retries once with the validation error included if it fails. Implement classify and summarize with typed results.
• Learn and understand: prompt-only JSON vs provider-enforced schemas; why you still validate; failure modes such as truncated output, extra fields and wrong types.
• Break it: feed malformed and truncated responses through the mock.

Step 1.5: Streaming, timeouts and errors
• Build: async streaming of partial output; a clear error taxonomy (timeout, rate limit, provider error, validation error); retries with exponential backoff and jitter; a hard cap on attempts.
• Learn and understand: async I/O basics; which errors are worth retrying and which are not; why unbounded retries are dangerous.

Step 1.6: Fallback and routing
• Build: config-driven fallback to a second provider on retryable failures, and simple model selection per task. Test a simulated outage.
• Learn and understand: fallback vs retry; the idea of a circuit breaker; when fallback changes output quality and how to record it.

Step 1.7: Cost, latency and caching
• Build: per-request logging of tokens, latency and estimated cost with a request ID; an exact-match cache used in tests and evaluations; a small cost report.
• Learn and understand: how cost scales with context size; cache keys; what prompt caching is and when it helps.
• Explain-check: estimate the cost per task of a workflow with three model calls.

Step 1.8: Prompts and context engineering
• Build: versioned prompt templates (the version is logged with every request), conversation storage, a history window, a token-budget function that selects context by priority, and a summarizer for old turns. Run one experiment comparing full, trimmed and summarized history and write your observations.
• Learn and understand: system instructions vs few-shot examples; models use long context unevenly, so selecting beats appending; stale, conflicting and untrusted context.
• Explain-check: why is context selected, not merely appended?

Step 1.9: Tool-calling agent loop without a framework
• Build: a typed tool schema, a calculator tool, a read-only lookup tool, the cycle model -> tool call -> application executes -> result back to model, with a max-step limit, timeout, inspectable state (goal, messages, observations) and clear stop conditions.
• Learn and understand: the ReAct pattern; function calling protocol; why the application, not the model, executes tools and validates arguments; how loops are prevented.
• Break it: invalid arguments, a tool that raises, a model that never stops.
• Explain-check: draw a sequence diagram and trace one full run by hand.

Step 1.10: Package it
• Build: README with setup and usage, architecture diagram, cost table, passing CI on mocks.
• Project 1 interview questions: How do you handle a provider outage? How do you stop an agent loop? Why validate structured output? How would you estimate and reduce cost? How do you test code that depends on a non-deterministic model?
