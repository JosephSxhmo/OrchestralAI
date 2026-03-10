# Orchestral AI Implementation: Document Analysis

This repository contains a vanilla Python implementation of a Hierarchical Parent-Subagent architecture for Document Analysis, inspired by Section 5.5 of "Orchestral AI: A Framework for Agent Orchestration".

## Architecture Overview

1. **Parent Agent (The Strategist)**:
   - Takes the high-level user prompt.
   - Delegates exploratory tasks to the subagent using the single tool `delegate_to_subagent`.
   - Never touches the filesystem directly, thereby avoiding "context pollution" from reading irrelevant or messy files.

2. **Subagent (The Explorer)**:
   - Receives a targeted task and specific directory.
   - Has access to raw filesystem tools: `list_directory` and `read_file`.
   - Loops synchronously, testing different directories and files until it finds the requested target.
   - Returns a concise summary back to the Parent Agent.

## Key Features (Llama 3 8B Guardrails)

Because Llama 3 8B can sometimes struggle with strict JSON schemas, the implementation includes heavy guardrails:
- **Iteration Limits (`max_iterations=6`)**: Prevents the agent from getting stuck in infinite tool-calling loops.
- **Try/Except Fallbacks**: Captures `json.JSONDecodeError` if the model hallucinates or incorrectly formats tool parameters.
- **Self-Correction Loops**: Appends a system/tool mock message to the history instructing the LLM to correct its formatting when errors occur (without crashing the script).
- **Chatty Model Handling**: Detects if the model is attempting to converse rather than act, issuing a prompt to strictly use the required tools.

## Setup & Running Locally

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Make sure you have Ollama running locally with Llama 3.1 downloaded (the base Llama 3 does not support the OpenAI tool calling API):
   ```bash
   ollama pull llama3.1
   ollama run llama3.1
   ```

3. Run the complete test suite:
   ```bash
   python main.py
   ```

### Execution Trace
When running `main.py`, you will see a detailed execution trace showing the explicit orchestration pattern inside the terminal output. It will set up the mock environment, trigger the Parent Agent, observe it yielding to the Subagent, trace the Subagent's `list_directory` and `read_file` operations, and finally wrap up the summary.
