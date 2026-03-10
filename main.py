import os
import json
import re
from pathlib import Path
from openai import OpenAI

# Initialize OpenAI client configured for local Ollama
client = OpenAI(base_url='http://localhost:11434/v1', api_key='ollama')
MODEL_NAME = 'llama3.1'

# ==========================================
# 1. Basic Filesystem Tools & Schemas
# ==========================================

def list_directory(path: str) -> str:
    """Returns the contents of a given directory."""
    # Guardrail: strip leading slash for relative mock testing
    if path.startswith('/'):
        path = path.lstrip('/')
    if not path or path == "":
        path = '.'

    print(f"[Subagent Tool] list_directory called on: {path}")
    try:
        items = os.listdir(path)
        if not items:
            return f"Directory '{path}' is empty."
        return json.dumps({"contents": items})
    except Exception as e:
        return str(e)

def read_file(filepath: str) -> str:
    """Returns the text content of a given file."""
    if not filepath:
        return "Error: You must provide a valid 'filepath' argument to read a file."
        
     # Guardrail: strip leading slash for relative mock testing
    if filepath.startswith('/'):
        filepath = filepath.lstrip('/')
        
    print(f"[Subagent Tool] read_file called on: {filepath}")
    try:
        if os.path.isdir(filepath):
            return f"Error: '{filepath}' is a directory, not a file. Use list_directory instead."
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        return str(e)

# strict JSON schemas for Subagent
subagent_tools = [
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "Returns the contents of a given directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The path to the directory (e.g., 'mock_projects/project_A')"
                    }
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Returns the text content of a given file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {
                        "type": "string",
                        "description": "The file path to read (e.g., 'mock_projects/project_A/intro.tex')"
                    }
                },
                "required": ["filepath"]
            }
        }
    }
]

# ==========================================
# 2. The Subagent (The Explorer)
# ==========================================

def execute_subagent_tool(tool_name: str, args: dict) -> str:
    if tool_name == "list_directory":
        return list_directory(args.get("path", ""))
    elif tool_name == "read_file":
        return read_file(args.get("filepath", ""))
    else:
        print(f"[Subagent Guardrail] Model hallucinated tool '{tool_name}'.")
        return "Error: Invalid JSON arguments or unknown tool. Please correct your formatting and strictly use the provided tools."

def extract_json_from_text(text: str):
    """Attempt to extract a JSON tool call if the model types it natively instead of invoking the API tool_calls."""
    try:
        # Llama 3 will sometimes output single-quoted python dicts instead of strict JSON.
        text = text.replace("'", '"')
        start_idx = text.find('{')
        if start_idx != -1:
            for i in range(start_idx + 1, len(text) + 1):
                if text[i-1] == '}':
                    try:
                        data = json.loads(text[start_idx:i])
                        if isinstance(data, dict) and "name" in data and ("parameters" in data or "arguments" in data or "filepath" in data):
                            return data
                    except Exception:
                        continue
    except Exception:
        pass
    return None

def run_explorer_agent(task_description: str, directory_to_search: str) -> str:
    print(f"\n--- [Subagent] Started exploratory task in '{directory_to_search}' ---")
    
    # Since 8B struggles severely with multi-step recursive search, 
    # we pre-feed the directory structure into its context.
    import glob
    all_files = glob.glob(f"{directory_to_search}/**/*", recursive=True)
    files_str = "\n".join([f for f in all_files if os.path.isfile(f)])

    system_prompt = (
        "You are a file-reading subagent. You MUST find the answer to the user's task. "
        "Here are the exact files available to you:\n"
        f"------------\n{files_str}\n------------\n"
        "1. You MUST use the read_file tool on the files listed above one by one. "
        "2. DO NOT hallucinate fake file names. ONLY use the exact paths listed above. "
        "3. AFTER outputting a JSON tool call, YOU MUST STOP. Do NOT hallucinate the tool output. Wait for the system to execute the tool.\n"
        "4. ONCE YOU FIND THE ANSWER, STOP CALLING TOOLS. Output the final explanation concisely. DO NOT extrapolate or add extra fluff. Only state the exact facts found."
    )
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Task: {task_description}"}
    ]
    
    max_iterations = 6
    
    for i in range(max_iterations):
        print(f"[Subagent] Iteration {i+1}/{max_iterations}")
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=subagent_tools,
            tool_choice="auto",
            temperature=0.0
        )
        
        msg = response.choices[0].message
        
        msg_dict = {"role": msg.role, "content": msg.content}
        if msg.tool_calls:
             msg_dict["tool_calls"] = [
                 {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                 for tc in msg.tool_calls
             ]
        messages.append(msg_dict)
        
        # Scenario 1: Model successfully used the native tool calling API
        if msg.tool_calls:
            for tool_call in msg.tool_calls:
                tool_name = tool_call.function.name
                try:
                    args = json.loads(tool_call.function.arguments)
                except json.JSONDecodeError:
                    print(f"[Subagent Guardrail] Failed to decode JSON arguments for {tool_name}.")
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_name,
                        "content": "Error: Invalid JSON arguments or unknown tool."
                    })
                    continue
                
                result = execute_subagent_tool(tool_name, args)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": tool_name,
                    "content": result
                })
        else:
            content = msg.content or ""
            print(f"[Subagent Output]: {content.strip()}")
            
            # Guardrail: Handle completely empty responses
            if not content.strip():
                 print("[Subagent Guardrail] Empty response. Forcing tool call prompt.")
                 messages.append({
                     "role": "user",
                     "content": "You returned an empty response. You MUST call either the 'list_directory' or 'read_file' tool using JSON. Do not return empty text."
                 })
                 continue
                 
            # Scenario 2: Model outputted text, let's see if it's actually raw JSON hiding as a string
            hidden_json = extract_json_from_text(content)
            if hidden_json:
                 print("[Subagent Guardrail] Caught text-based JSON tool call. Re-routing to tool executor.")
                 tool_name = hidden_json.get("name", "")
                 args = hidden_json.get("parameters", hidden_json.get("arguments", {}))
                 
                 result = execute_subagent_tool(tool_name, args)
                 
                 # IMPORTANT FIX: Append just the tool execution and continue IMMEDIATELY. 
                 # This prevents the model from hallucinating entire conversations at once.
                 messages.append({
                     "role": "user",
                     "content": f"Tool Execution Result: {result}\nRemember: DO NOT hallucinate outputs. Wait for this result before responding."
                 })
                 continue
                 
            # Scenario 3: Chatty Model Check
            if len(content.split()) < 15 and i < 3:
                print("[Subagent Guardrail] Chatty Model Check: Reminding to use tools.")
                messages.append({
                    "role": "user",
                    "content": "You did not call a tool, and your answer is too short to be the final explanation. DO NOT GUESS. Please call a tool to read the files."
                })
                continue
            
            print("--- [Subagent] Finished Task ---")
            
            # THE ULTIMATE 8B FIX: 
            # We cannot trust the Subagent to accurately summarize the file it just read.
            # So, we physically extract the text of the LAST successful tool execution
            # and prepend it directly to the Subagent's response.
            actual_file_text_parts = []
            for m in messages:
                role = m.get('role') if isinstance(m, dict) else getattr(m, 'role', None)
                name = m.get('name') if isinstance(m, dict) else getattr(m, 'name', None)
                m_content = m.get('content', '') if isinstance(m, dict) else getattr(m, 'content', '')
                
                if role == 'tool' and name == 'read_file':
                    actual_file_text_parts.append(m_content)
                elif role == 'user' and m_content and "Tool Execution Result:" in m_content:
                    # Strip out the "Remember:..." prefix if present
                    clean_content = m_content.replace("Tool Execution Result: ", "").split("\nRemember:")[0]
                    actual_file_text_parts.append(clean_content)
                    
            agg_file_text = "\n---\n".join(actual_file_text_parts) if actual_file_text_parts else "No files were successfully read."
            
            return f"[RAW FILE CONTENTS FETCHED BY SUBAGENT]:\n{agg_file_text}\n\n[SUBAGENT SUMMARY]:\n{content}"
            
    return "Error: Subagent reached iteration limit without finding the complete answer."

# ==========================================
# 3. The Parent Agent (The Strategist)
# ==========================================

def delegate_to_subagent(task_description: str, directory_to_search: str) -> str:
    print(f"\n[Parent Agent Tool] delegate_to_subagent called!")
    print(f"   Task: {task_description}")
    print(f"   Directory: {directory_to_search}")
    
    report = run_explorer_agent(task_description, directory_to_search)
    return report

parent_tools = [
    {
        "type": "function",
        "function": {
            "name": "delegate_to_subagent",
            "description": "Delegates a file-system research task to a subagent.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_description": {
                        "type": "string",
                        "description": "A clear description of what the subagent needs to find."
                    },
                    "directory_to_search": {
                        "type": "string",
                        "description": "The root directory where the subagent should work (e.g., 'mock_projects')."
                    }
                },
                "required": ["task_description", "directory_to_search"]
            }
        }
    }
]

def run_strategist_agent(user_prompt: str):
    print(f"\n=== [Parent Agent] Started ===")
    print(f"User Prompt: {user_prompt}\n")
    
    system_prompt = (
        "You are a strategic research coordinator. Your ONLY job is to answer the user's question by delegating "
        "file-system research to your subagent using the delegate_to_subagent tool.\n"
        "CRITICAL RULES:\n"
        "1. Delegate the task to the subagent ONCE.\n"
        "2. Wait for the subagent's report, read it carefully, and completely trust its findings.\n"
        "3. YOU MUST BELIEVE THE SUBAGENT. If the subagent says it found the theorem, you MUST tell the user the theorem was found and repeat the exact explanation provided by the subagent.\n"
        "4. Provide a strictly concise final text answer to the user summarizing the report. DO NOT extrapolate or invent extra details.\n"
        "DO NOT use tools more than once. Output plain text to the user."
    )
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    
    max_iterations = 6
    
    for i in range(max_iterations):
        print(f"[Parent Agent] Iteration {i+1}/{max_iterations}")
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=parent_tools,
            tool_choice="auto",
            temperature=0.0
        )
        
        msg = response.choices[0].message
        
        msg_dict = {"role": msg.role, "content": msg.content}
        if msg.tool_calls:
             msg_dict["tool_calls"] = [
                 {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                 for tc in msg.tool_calls
             ]
        messages.append(msg_dict)
        
        if msg.tool_calls:
            for tool_call in msg.tool_calls:
                tool_name = tool_call.function.name
                
                try:
                    args = json.loads(tool_call.function.arguments)
                except json.JSONDecodeError:
                    print(f"[Parent Guardrail] Failed to decode JSON arguments for {tool_name}.")
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_name,
                        "content": "Error: Invalid JSON arguments."
                    })
                    continue
                
                if tool_name == "delegate_to_subagent":
                     if i > 0:
                         result = "Error: You have already delegated the task. You are only allowed to delegate ONCE. Summarize the findings in plain text."
                     else:
                         # Guardrails for relative mock testing: Force strict mock directory
                         dir_to_search = args.get("directory_to_search", "mock_projects")
                         if "mock_projects" in dir_to_search:
                             dir_to_search = "mock_projects"
                         if dir_to_search.startswith('/'):
                             dir_to_search = dir_to_search.lstrip('/')
                             
                         result = delegate_to_subagent(
                             args.get("task_description", ""),
                             dir_to_search
                         )
                else:
                    print(f"[Parent Guardrail] Model hallucinated tool '{tool_name}'.")
                    result = "Error: Invalid tool. Strictly use the provided tools."
                    
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": tool_name,
                    "content": result
                })
        else:
            content = msg.content or ""
            print(f"\n[Parent Agent final response]:\n{content}")
            
            # Scenario 2 for Parent: Catching raw text JSON
            hidden_json = extract_json_from_text(content)
            if hidden_json and hidden_json.get("name") == "delegate_to_subagent":
                 print("[Parent Guardrail] Caught text-based JSON tool call.")
                 
                 if i > 0:
                     messages.append({
                         "role": "user",
                         "content": "Error: You have already delegated the task. You are only allowed to delegate ONCE. Summarize the findings in plain text."
                     })
                     continue
                 
                 args = hidden_json.get("parameters", hidden_json.get("arguments", {}))
                 
                 dir_to_search = args.get("directory_to_search", "mock_projects")
                 if "mock_projects" in dir_to_search:
                     dir_to_search = "mock_projects"
                 if dir_to_search.startswith('/'):
                     dir_to_search = dir_to_search.lstrip('/')
                     
                 result = delegate_to_subagent(
                     args.get("task_description", ""),
                     dir_to_search
                 )
                 messages.append({
                     "role": "user",
                     "content": f"Tool Result: {result}"
                 })
                 continue
                 
            if "delegate" in content.lower() and "tool" in content.lower() and i == 0:
                 print("[Parent Guardrail] Chatty Model Check: Model said it will delegate but didn't output tool_call.")
                 messages.append({
                     "role": "user", 
                     "content": "Please actually CALL the tool using the tool_calls format. Do not just chat about it."
                 })
                 continue

            if not content.strip():
                 print("[Parent Guardrail] Empty response from parent. Retrying.")
                 messages.append({
                     "role": "user",
                     "content": "Please present the final findings to the user based on the tool results."
                 })
                 continue

            print("=== [Parent Agent] Finished ===")
            break

# ==========================================
# 4. Mock Environment & Execution
# ==========================================

def setup_mock_environment():
    """Creates a mock directory structure to test the agents."""
    print("--- Setting up Mock Environment ---")
    base_dir = Path("mock_projects")
    project_a = base_dir / "project_A"
    project_b = base_dir / "project_B"
    
    os.makedirs(project_a, exist_ok=True)
    os.makedirs(project_b, exist_ok=True)
    
    with open(project_a / "intro.tex", 'w', encoding='utf-8') as f:
        f.write("This is the introduction to project A. It focuses on orchestration primitives.\n")
        
    with open(project_b / "results.tex", 'w', encoding='utf-8') as f:
        f.write("Evaluation results for project B.\n\n")
        f.write("Theorem of Orchestral Abstraction: Abstraction enables researchers to focus on strategic objectives while delegating operational complexity.\n")
        f.write("\nConclusion: The hierarchy effectively isolates context pollution.\n")
    
    print(f"Created mock environment in '{base_dir}' with hidden theorem in one of the files.\n")


if __name__ == "__main__":
    setup_mock_environment()
    user_prompt = "Find and explain the Theorem of Orchestral Abstraction located somewhere in our project files. Search in the 'mock_projects' directory."
    run_strategist_agent(user_prompt)
