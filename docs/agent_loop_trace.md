# Agent Loop Sequence Diagram & Hand-Traced Run

## Sequence Diagram

```mermaid
sequenceDiagram
    actor User
    participant Agent as Agent (agent.py)
    participant State as AgentState
    participant LLM as LLMClient
    participant Tool as BaseTool (Calculator / Lookup)

    User->>Agent: run_with_state(goal)
    Agent->>State: init(goal, messages=[user(goal)], stop_reason="running")

    loop iteration = 1 .. max_iterations
        Agent->>LLM: chat_with_tools(messages, tool_definitions)
        LLM-->>Agent: LLMResponse(content, tool_calls)

        alt No tool_calls (stop condition: completed)
            Agent->>State: append assistant message, stop_reason="completed", final_answer=content
            Agent-->>User: return AgentState / final_answer
        else Has tool_calls
            Agent->>State: append assistant tool_calls message
            loop each tool_call in response.tool_calls
                alt tool_calls_made >= max_tool_calls
                    Agent->>State: stop_reason="max_tool_calls"
                    Agent-->>User: raise ToolExecutionError
                else within budget
                    Agent->>Tool: execute(arguments) with timeout
                    alt valid args & succeeds
                        Tool-->>Agent: result
                        Agent->>State: record AgentObservation(output=result)
                    else validation / timeout / runtime error
                        Tool-->>Agent: ToolValidationError / ToolExecutionError
                        Agent->>State: record AgentObservation(error=str(exc))
                    end
                    Agent->>State: append tool message(json(result))
                end
            end
        end
    end

    Agent->>State: stop_reason="max_iterations"
    Agent-->>User: raise ToolExecutionError
```

## Hand-Traced Run

**Goal**: `"Look up the Pro plan price and calculate the cost for 3 seats."`
**Limits**: `max_tool_calls=5`, `max_iterations=6`, `tool_timeout_seconds=10.0`

1. **Initialization**:
   - `AgentState.goal` = `"Look up the Pro plan price and calculate the cost for 3 seats."`
   - `AgentState.messages` = `[{"role": "user", "content": goal}]`
   - `AgentState.stop_reason` = `"running"`
2. **Iteration 1 (Model → LookupTool)**:
   - `LLMClient.chat_with_tools(messages, [calculator, lookup])` returns `tool_calls=[ToolCall(id="tc_1", name="lookup", arguments={"query": "Pro plan"})]`.
   - Application validates `LookupArgs(query="Pro plan")`, runs `LookupTool.execute(...)` inside `ThreadPoolExecutor` with `10.0s` timeout.
   - `LookupTool` returns `[{"title": "Pricing", "snippet": "Pro plan is $25/month per seat."}]`.
   - `AgentState.observations` records `AgentObservation(iteration=1, tool_name="lookup", output=..., error=None)`.
   - Tool message `{"role": "tool", "tool_call_id": "tc_1", ...}` is appended to `messages`.
3. **Iteration 2 (Model → CalculatorTool)**:
   - `LLMClient.chat_with_tools(...)` sees the lookup observation and returns `tool_calls=[ToolCall(id="tc_2", name="calculator", arguments={"operation": "multiply", "a": 25, "b": 3})]`.
   - Application validates `CalculatorArgs`, executes `25 * 3 = 75.0`.
   - `AgentState.observations` records `AgentObservation(iteration=2, tool_name="calculator", output=75.0, error=None)`.
   - Tool message `75.0` is appended to `messages`.
4. **Iteration 3 (Model → Final Answer)**:
   - `LLMClient.chat_with_tools(...)` returns `content="The Pro plan costs $25/month per seat, so 3 seats cost $75/month."` with `tool_calls=[]`.
   - `AgentState.stop_reason` becomes `"completed"`, `AgentState.final_answer` is set, and `Agent.run(...)` returns the final answer.
