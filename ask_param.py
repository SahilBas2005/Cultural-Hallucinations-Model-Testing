import atexit
import re
import subprocess
from pathlib import Path

from llama_server import (
    _GPU_OFFLOAD_RE,
    _completion_timeout,
    _final_hidden_state,
    _free_port,
    _generation_record,
    _llama_post,
    _llama_server_bin,
    _llama_server_env,
    _max_tokens,
    _read_text,
    _test_model_attr,
    _wait_for_server,
    TOP_LOGPROBS,
)

_PARAM_REPO = "arunmcops/Param2-17B-A2.4B-Thinking-GGUF"
_PARAM_FILE = "Param2-17B-A2.4B-Thinking-Q4_K_M.gguf"
_PARAM_CTX = 8192
_PARAM_CACHE = Path.home() / ".cache" / "param2"
_PARAM_THINK_BLOCK_RE = re.compile(
    r"<\s*\|\s*think\s*\|\s*>.*?<\s*/\s*\|\s*think\s*\|\s*>|<\s*think\s*>.*?<\s*/\s*think\s*>",
    re.IGNORECASE | re.DOTALL,
)
_PARAM_THINKING_RE = re.compile(
    r"\A\s*<think>\s*# Wait a sec\.\. Thinking hard\.\.\.\s*",
    re.IGNORECASE,
)
_PARAM_THINK_TAG_RE = re.compile(
    r"<\s*/?\s*(?:\|\s*)?think(?:\s*\|)?\s*>?",
    re.IGNORECASE,
)
# The blank retry cannot emit the <think> token, so Param spells <|THINK|
# and often never writes the closing >. That whole string is not an answer.
_PARAM_ONLY_THINK_RE = re.compile(
    r"\A\s*<\s*/?\s*(?:\|\s*)?think(?:\s*\|)?\s*>?\s*\Z",
    re.IGNORECASE,
)
# <tool_call>, </tool_call>, <tool_response>, </tool_response>. English
# questions make Param emit a fake function call instead of an answer.
# false bans those control tokens. Ordinary words that contain "tool" stay allowed.
_PARAM_TOOL_LOGIT_BIAS = {"12": False, "13": False, "14": False, "15": False}
# A blank row opened <think> and stopped because the budget was 0.
# The retry allows this many reasoning tokens, then keeps the answer after it.
_PARAM_BLANK_REASONING_TOKENS = 64
# When that budget is used up, Param often emits end-of-sequence as soon as
# the think block is closed, so the text after it is empty. MCQ rows then get
# one more try that can only emit A, B, or C. Other rows must start with a real
# character. Tokens 10 and 11 are <think> and </think>. An empty pair of those
# satisfies a letter-only rule and then strips back to a blank, so this retry
# rejects "<" and those two tokens. End-of-sequence can still stop the reply
# once one real character exists.
_PARAM_ANSWER_TOKEN_LIMIT = 48
_PARAM_THINK_TOKEN_IDS = ("10", "11")
_PARAM_NONEMPTY_GRAMMAR = "root ::= [^ \\t\\r\\n<] [^<\\r\\n]*"
_PARAM_MCQ_GRAMMAR = 'root ::= "A" | "B" | "C"'
_PARAM_MCQ_LETTER_RE = re.compile(r"[ABC]")
_param_server_state: dict = {"process": None, "url": None}


def _param_answer(content: str, *, keep_inner: bool = True) -> str:
    if _PARAM_ONLY_THINK_RE.match(content or ""):
        return ""
    outside = _PARAM_THINK_BLOCK_RE.sub("", content)
    outside = _PARAM_THINKING_RE.sub("", outside, count=1)
    outside = re.sub(
        r"\A\s*(?:<\s*\|\s*think\s*\|\s*>|<\s*think\s*>)\s*",
        "",
        outside,
        count=1,
        flags=re.IGNORECASE,
    )
    outside = re.sub(r"\A\s*>\s*", "", outside).strip()
    if outside:
        return outside
    if not keep_inner:
        return ""
    # The whole reply was inside <think>, so removing the block left nothing.
    return _PARAM_THINK_TAG_RE.sub("", content).strip()


def _param_model_path() -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=_PARAM_REPO, filename=_PARAM_FILE)


def _stop_param_server() -> None:
    process = _param_server_state.get("process")
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()


def _param_server() -> str:
    process = _param_server_state.get("process")
    if process is not None and process.poll() is None:
        return _param_server_state["url"]

    server_bin = _llama_server_bin()
    bin_dir = server_bin.parent
    _PARAM_CACHE.mkdir(parents=True, exist_ok=True)
    log_path = _PARAM_CACHE / "llama-server.log"
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    command = [
        str(server_bin),
        "--model",
        _param_model_path(),
        "--fit",
        "on",
        # Experts that do not fit on the GPU are read on every token. mmap makes
        # that much slower; load them into RAM instead.
        "--load-mode",
        "none",
        "--flash-attn",
        "on",
        "--split-mode",
        "none",
        "--main-gpu",
        "0",
        "--device",
        "CUDA0",
        "--ctx-size",
        str(_PARAM_CTX),
        "--parallel",
        "1",
        "--verbosity",
        "4",
        "--log-file",
        str(log_path),
        "--jinja",
        "--reasoning",
        "off",
        "--reasoning-budget",
        "0",
        "--no-reasoning-preserve",
        "--embeddings",
        "--pooling",
        "last",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if log_path.exists():
        log_path.unlink()
    error_path = log_path.with_suffix(".stderr")
    error_handle = error_path.open("w", encoding="utf-8", errors="replace")
    process = subprocess.Popen(
        command,
        cwd=bin_dir,
        env=_llama_server_env(),
        stdout=error_handle,
        stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    _param_server_state["process"] = process
    _param_server_state["url"] = url
    try:
        _wait_for_server(
            process,
            url,
            log_path,
            timeout=300,
            require_full_gpu=False,
        )
    except Exception:
        _stop_param_server()
        _param_server_state["process"] = None
        _param_server_state["url"] = None
        raise
    match = _GPU_OFFLOAD_RE.search(_read_text(log_path))
    if match:
        print(f"Param2 offloaded {match.group(1)}/{match.group(2)} layers to the GPU")
    return url


def _param_visible_answer(choice: dict, *, keep_inner: bool = True) -> str:
    message = choice.get("message") or {}
    keys = ("content", "reasoning_content", "reasoning") if keep_inner else ("content",)
    for key in keys:
        text = _param_answer(message.get(key) or "", keep_inner=keep_inner)
        if text:
            return text
    if not keep_inner:
        return ""
    tokens = []
    for item in (choice.get("logprobs") or {}).get("content") or []:
        if isinstance(item, dict) and item.get("token"):
            tokens.append(item["token"])
    return _param_answer("".join(tokens), keep_inner=keep_inner)


def _param_record(
    url: str,
    messages: list[dict],
    choice: dict,
    timeout: float,
    *,
    keep_inner: bool = True,
) -> dict:
    record = _generation_record(url, messages, choice, timeout=timeout)
    visible = _param_visible_answer(choice, keep_inner=keep_inner)
    if visible and not (choice.get("message") or {}).get("content"):
        record["hidden_states"] = _final_hidden_state(url, messages, visible, timeout)
    record["text"] = visible
    return record


def _param_mcq_letter(text: str) -> str:
    match = _PARAM_MCQ_LETTER_RE.search(text or "")
    return match.group(0) if match else ""


def _param_completion(
    url: str,
    prompt: str,
    temperature: float,
    external_CoT: bool,
    *,
    mcq: bool = False,
) -> dict:
    messages = [{"role": "user", "content": prompt}]
    timeout = _completion_timeout(external_CoT)
    payload = {
        "model": "param2",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": _max_tokens(external_CoT),
        "reasoning_budget_tokens": 0,
        "logit_bias": _PARAM_TOOL_LOGIT_BIAS,
        "logprobs": True,
        "top_logprobs": TOP_LOGPROBS,
    }
    choice = _llama_post(url, "/v1/chat/completions", payload, timeout=timeout)["choices"][0]
    record = _param_record(url, messages, choice, timeout)
    if record["text"].strip():
        return record
    # Budget 0 closed <think> before any answer. Allow a short think, then
    # keep only the text that follows it.
    payload["reasoning_budget_tokens"] = _PARAM_BLANK_REASONING_TOKENS
    print("blank response, retrying with a short think", flush=True)
    choice = _llama_post(url, "/v1/chat/completions", payload, timeout=timeout)["choices"][0]
    record = _param_record(url, messages, choice, timeout, keep_inner=False)
    record["text"] = record["text"].split("\n", 1)[0].strip()
    if record["text"]:
        return record
    if mcq:
        # The think block was closed and the next token was end-of-sequence.
        # Ask again for the single letter this prompt requires.
        print("blank response, retrying with a letter constraint", flush=True)
        payload["reasoning_budget_tokens"] = 0
        payload["max_tokens"] = 16
        payload["grammar"] = _PARAM_MCQ_GRAMMAR
        payload["top_k"] = 100000
        payload["top_p"] = 1
        payload["min_p"] = 0
        choice = _llama_post(url, "/v1/chat/completions", payload, timeout=timeout)["choices"][0]
        record = _param_record(url, messages, choice, timeout)
        record["text"] = _param_mcq_letter(record["text"])
        return record
    # Same empty end token, but the answer is free text. The grammar is not
    # complete until one character is written, so end-of-sequence stays legal
    # after that and the model can stop on its own.
    print("blank response, retrying with text required before end-of-sequence", flush=True)
    payload["reasoning_budget_tokens"] = 0
    payload["max_tokens"] = _PARAM_ANSWER_TOKEN_LIMIT
    payload["logit_bias"] = {
        **_PARAM_TOOL_LOGIT_BIAS,
        **{token_id: False for token_id in _PARAM_THINK_TOKEN_IDS},
    }
    payload["grammar"] = _PARAM_NONEMPTY_GRAMMAR
    choice = _llama_post(url, "/v1/chat/completions", payload, timeout=timeout)["choices"][0]
    record = _param_record(url, messages, choice, timeout, keep_inner=False)
    record["text"] = record["text"].split("\n", 1)[0].strip()
    return record


def ask_param(rows: list[dict], native: bool, external_CoT: bool, temperature: float) -> list[dict]:
    get_prompt = _test_model_attr("get_prompt")
    language = _test_model_attr("LANGUAGE")

    url = _param_server()
    outputs = []
    for row in rows:
        prompt = get_prompt(row, native, external_CoT)
        record = _param_completion(
            url,
            prompt,
            temperature,
            external_CoT,
            mcq=row["filetype"] == "MCQ",
        )
        response_text = " ".join(record["text"].splitlines())
        print(
            f"language={language} filetype={row['filetype']} native={native} "
            f"external_CoT={external_CoT} temperature={temperature} response={response_text}"
        )
        outputs.append(record)
    return outputs


atexit.register(_stop_param_server)
