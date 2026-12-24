"""The proposer: a local model driving the tool loop that writes candidates.

This replaces Meta-Harness's ``claude_wrapper.py``. Its README names exactly one
requirement for a substitute — "a wrapper that cleanly logs proposer
interactions" — so every request, every tool call and every result is written to
a JSONL transcript, and the per-session counters the outer loop needs to decide
whether this backend is working at all are returned alongside.

Three things are specific to serving Qwen3.8-27B through vLLM:

  * Thinking is parsed out into a separate ``reasoning`` field by
    ``--reasoning-parser qwen3``. It never comes back as ``content``, and it
    must not be fed back as content either.
  * Because thinking consumes the budget, ``max_tokens`` has to be generous.
    A 16-token cap returns an empty message with ``finish_reason: length``.
  * The backend is a URL. Swapping in Qwen3.8-Flash-Next, GLM-4.6V, or a hosted
    model is a config change, which matters because a 27B writing training code
    is the largest single risk in this design.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field

from openai import OpenAI, APIConnectionError, APITimeoutError

from proposer.tools import TOOLS, dispatch, write_program, write_controlled_program

# Handlers for the content channel, keyed by marker. These call the write
# functions directly rather than going through ``dispatch``: the functions are
# deliberately absent from the advertised tool schema, so a dispatch lookup for
# them fails. collect_literature.py swaps this for its own entry writer.
CONTENT_WRITERS = {"WRITE_PROGRAM": write_program, "WRITE_CONTROLLED_PROGRAM": write_controlled_program}

DEFAULT_BASE_URL = os.environ.get("PROPOSER_BASE_URL", "http://127.0.0.1:8000/v1")
DEFAULT_MODEL = os.environ.get("PROPOSER_MODEL", "Qwen3.8-27B")
DEFAULT_API_KEY = os.environ.get("PROPOSER_API_KEY", "EMPTY")


@dataclass(frozen=True)
class GenPhase:
    """Generation settings for one kind of turn."""

    name: str
    thinking: bool
    max_tokens: int
    temperature: float


# Thinking is not free and it is not always useful. Measured on this server,
# a trivial question costs 36 completion tokens with thinking on and 4 with it
# off — and at 27 tok/s per stream, an 8192-token budget is a five-minute turn.
# In the first parallel run most turns were file reads, where the model needs to
# emit a tool call and nothing else, yet each one was billed a full reasoning
# budget.
#
# Cutting max_tokens globally is the wrong fix: it truncates exactly the turn
# that matters, the one that synthesises a mechanism and writes it out. So the
# budget varies by what the turn has to do, and which turn that is is inferred
# from the tool that ran last rather than asked of the model.
PHASES = {
    # Measured over 206 sessions of the v2.3 run: `analyse` hit its 4,096
    # ceiling 73% of the time and `interpret` hit its 3,072 ceiling 85% of the
    # time, because thinking and the reply share `max_tokens`. The mean analyse
    # turn emitted 11,523 characters of reasoning -- all of it discarded on
    # truncation -- and 24 characters of content. That is roughly 1.5M
    # completion tokens spent producing nothing, and it is why `recover` (373
    # turns) and `rescue` (426) were the run's second and third most common
    # phases: the loop spent most of itself climbing out of its own truncation.
    "analyse": GenPhase("analyse", thinking=True, max_tokens=12288, temperature=0.3),
    # Reading files and listings: emit the next call, nothing to reason about.
    "browse": GenPhase("browse", thinking=False, max_tokens=1024, temperature=0.0),
    # A prototype just returned numbers; those have to be interpreted.
    "interpret": GenPhase("interpret", thinking=True, max_tokens=10240, temperature=0.3),
    # Past the deadline, or writing: propose a mechanism and commit to it. This
    # is the turn worth spending on, so it gets the full budget and enough
    # temperature to produce three candidates that differ.
    "synthesise": GenPhase("synthesise", thinking=True, max_tokens=16384, temperature=0.8),
    # Only reached after a turn was cut off mid-sentence. Two sessions in one
    # night ended at `length` with no program written: the model wrote a long
    # analysis first and ran out of budget before reaching its code block. A
    # retry at the same ceiling would hit the same wall, so this one is larger
    # and the instruction is to emit the code first.
    "rescue": GenPhase("rescue", thinking=False, max_tokens=24576, temperature=0.6),
    "recover": GenPhase("recover", thinking=False, max_tokens=2048, temperature=0.0),
}

# Which turns need reasoning, classified by what the previous tool did rather
# than by its name. The first version hardcoded the proposer's three read tools,
# so every collector tool — listing papers, reading a section — fell through to
# the expensive branch and was billed a full reasoning budget for what is really
# "emit the next call".
_BROWSE_TOOLS = {
    # proposer
    "read_file", "list_dir", "grep",
    # collector: fetching a paper or a source file is retrieval, not reasoning
    "search_papers", "paper_brief", "paper_sections", "paper_section",
    "list_local_methods", "read_local", "grep_local", "list_entries",
    # knowledge lookups are retrieval too
    "search_knowledge", "read_knowledge", "open_family",
    "list_source_repos", "list_source_files", "read_source",
}

# After a write, the model is either writing the next one or wrapping up; both
# want the full budget.
#
# These two tool names are the reason `synthesise` executed zero times in 206
# sessions. Large payloads stopped travelling through the tool channel -- see
# `extract_content_writes` -- so neither tool is registered any more, this set
# never matches, and the only other route to the phase was pre-empted by the
# forced rescue. The marker names from the content-write path are listed beside
# them so the phase is reachable again from the turn after a program is written.
_WRITE_TOOLS = {"write_program", "write_entry",
                "WRITE_PROGRAM", "WRITE_CONTROLLED_PROGRAM", "WRITE_ENTRY",
                "record_research"}

# Tools whose output is numbers that have to be interpreted before acting.
_INTERPRET_TOOLS = {"run_python"}


def choose_phase(last_tool: str | None, past_deadline: bool) -> GenPhase:
    """Pick generation settings for the coming turn."""
    if past_deadline:
        return PHASES["synthesise"]
    if last_tool is None:
        # The opening turn: decide what to look at. Cheap, no reasoning needed.
        return PHASES["browse"]
    if last_tool in _INTERPRET_TOOLS:
        return PHASES["interpret"]
    if last_tool in _WRITE_TOOLS:
        return PHASES["synthesise"]
    if last_tool in _BROWSE_TOOLS:
        return PHASES["browse"]
    return PHASES["interpret"]


# Tolerant on three axes, each for an observed failure:
#   - an optional colon and any case after the marker, because the instruction
#     is prose and the model paraphrases it;
#   - a closing fence that may be absent, because a reply that ends inside the
#     code block still contains a program worth import-checking. A truncated one
#     fails the check and is recorded as a failure, which is strictly better
#     than vanishing: one session wrote fifteen turns of work and produced
#     nothing because its fence was never closed.
_FENCE = re.compile(
    r"^[ \t]*(?P<marker>WRITE_PROGRAM|WRITE_CONTROLLED_PROGRAM|WRITE_ENTRY)[ \t]*:?[ \t]+(?P<name>[\w\-.]+)[ \t]*\n(?:[ \t]*\n)*"
    r"[ \t]*```[\w]*[ \t]*\n(?P<body>.*?)(?:\n[ \t]*```|\Z)",
    re.MULTILINE | re.DOTALL | re.IGNORECASE,
)


def extract_content_writes(content: str) -> list[tuple[str, str, str]]:
    """Find ``WRITE_PROGRAM <name>`` + fenced block pairs in a message body.

    This exists because the tool-call channel is not reliable for large
    payloads with this model. Measured over one run: 5 of 20 write attempts
    arrived with the small arguments present and the big one simply absent —
    ``{"name": "cand_i1_s1_0"}`` with no ``content`` at all, and
    ``finish_reason: tool_calls``, so not a truncated generation. The
    ``qwen3_coder`` parser appears to drop an argument when its value is a long
    block of code containing quotes and braces.

    Message content is not parsed by that layer, so routing programs through a
    fenced block in the reply survives. The tool stays available for small
    edits; this is the path that carries whole files.
    """
    return [
        (m.group("marker"), m.group("name"), m.group("body"))
        for m in _FENCE.finditer(content or "")
    ]


# Rough chars-per-token for budgeting. Deliberately conservative: overshooting
# the window costs the whole session, undershooting costs a little context.
CHARS_PER_TOKEN = 3.2

# Leave room for the reply. The window is 131,072 and the synthesise phase asks
# for 16,384 output, so the conversation has to stay well under the difference.
MAX_HISTORY_CHARS = int(95_000 * CHARS_PER_TOKEN)

# How many of the most recent tool results keep their full text.
KEEP_FULL_RESULTS = 4


def trim_history(messages: list[dict]) -> int:
    """Shrink old tool results in place; return how many characters were freed.

    A session reads files, runs prototypes, and accumulates every result
    verbatim. With ``read_file`` formerly returning up to 60k characters, one
    session reached 114,689 input tokens against a 131,072 limit and died with a
    400 from the server — losing eighteen turns of work at the moment it was
    about to write.

    Only tool results are trimmed, and only the older ones. The model's own
    messages carry its reasoning chain and the system prompt carries the rules;
    what is safe to drop is the raw text of a file it read six turns ago, which
    it has already extracted what it needed from.
    """
    total = sum(len(str(m.get("content") or "")) for m in messages)
    if total <= MAX_HISTORY_CHARS:
        return 0

    tool_idx = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    freed = 0
    for i in tool_idx[:-KEEP_FULL_RESULTS] if len(tool_idx) > KEEP_FULL_RESULTS else []:
        body = str(messages[i].get("content") or "")
        if len(body) <= 600:
            continue
        messages[i]["content"] = (
            body[:400] + f"\n... [{len(body) - 400} chars trimmed to fit the "
            f"context window; re-read if you still need them]"
        )
        freed += len(body) - 400
        if total - freed <= MAX_HISTORY_CHARS:
            break
    return freed


def context_chars(messages, schemas):
    return len(json.dumps({"messages": messages, "tools": schemas}, ensure_ascii=False))


def compact_context(messages, schemas, token_limit, chars_per_token=2.0):
    """Keep task, latest program/card and complete tool exchanges within budget."""
    limit = max(0, int((token_limit - 1024) * chars_per_token))
    before = context_chars(messages, schemas)
    protected = set()
    for predicate in (
        lambda m: bool(extract_content_writes(m.get("content", ""))),
        lambda m: any(c.get("function", {}).get("name") == "record_research" for c in m.get("tool_calls", [])),
    ):
        found = [i for i, m in enumerate(messages) if predicate(m)]
        if found:
            protected.add(id(messages[found[-1]]))
    for cap in (3000, 600):
        for message in messages[2:]:
            if context_chars(messages, schemas) <= limit:
                break
            if message.get("role") == "tool" and len(message.get("content", "")) > cap:
                message["content"] = message["content"][:cap] + "\n[abridged; full result retained in trace]"
    # Remove old exchanges as units, so assistant tool calls never lose replies.
    i = 2
    while context_chars(messages, schemas) > limit and i < len(messages) - 3:
        end = i + 1
        while end < len(messages) and messages[end].get("role") == "tool":
            end += 1
        if end > len(messages) - 3 or any(id(m) in protected for m in messages[i:end]):
            i = end
        else:
            del messages[i:end]
    after = context_chars(messages, schemas)
    return max(0, before - after), after <= limit


def final_delivery_messages(messages, card, candidate, max_chars, strict_control=False):
    """Project audited evidence to text so a tool-trained model can emit code."""
    calls, evidence = {}, {}
    source = ''
    errors = []
    for message in messages[2:]:
        for call in message.get('tool_calls', []):
            calls[call['id']] = call['function']
        if message.get('role') == 'tool':
            call = calls.get(message.get('tool_call_id'), {})
            label = call.get('name', '') + ': ' + call.get('arguments', '')[:200]
            if call.get('name') in {'read_file', 'read_knowledge', 'read_source', 'run_python'}:
                evidence[label] = str(message.get('content', ''))[:10000]
        if message.get('role') == 'user' and ('failed' in str(message.get('content', '')) or '[harness]' in str(message.get('content', ''))):
            errors.append(str(message['content'])[:4000])
        for marker, name, body in extract_content_writes(message.get('content', '')):
            if name == candidate:
                source = body
    controlled = bool(strict_control and card.get('control_candidate'))
    marker = 'WRITE_CONTROLLED_PROGRAM' if controlled else 'WRITE_PROGRAM'
    contract = ("The block must contain only the changed method definition or single class attribute named in change_target. "
                "Do not include a class wrapper, imports, or PROGRAM. The harness copies the control and replaces that member. "
                if controlled else "The block must contain the complete program. ")
    fixed = (f"The research card is already stored: {json.dumps(card, ensure_ascii=False)}\n"
             f"Latest candidate source, to repair if present:\n{source}\n"
             f"Recent harness feedback:\n{chr(10).join(errors[-3:])}\n"
             f"Output plain text beginning exactly {marker} {candidate}, then a fenced python block. "
             + contract +
             "The block creates the file. No tool calls, XML, or further prototypes. "
             "Retain the declared hypothesis; use inherited API helpers for unchanged code.")
    remaining = max(0, max_chars - len(fixed) - sum(len(m.get('content', '')) for m in messages[:2]))
    notes = '\n\n'.join(label+'\n'+body for label, body in list(evidence.items())[-10:])
    return [dict(messages[0]), dict(messages[1]),
            {'role': 'user', 'content': 'Previously observed public API/source/prototype evidence:\n'+notes[:remaining]},
            {'role': 'user', 'content': fixed}]


@dataclass
class SessionStats:

    turns: int = 0
    tool_calls: int = 0
    tool_call_errors: int = 0
    programs_written: int = 0
    content_writes: int = 0
    programs_importable: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    thinking_turns: int = 0  # Explicitly enabled through a supported backend option.
    truncated_turns: int = 0
    history_trims: int = 0
    api_retries: int = 0
    unknown_completion_tokens: int = 0
    delivery_checks: int = 0
    delivery_failures: int = 0
    wall_seconds: float = 0.0
    stop_reason: str = ""
    phase_counts: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["wall_seconds"] = round(self.wall_seconds, 1)
        d["tool_error_rate"] = (
            round(self.tool_call_errors / self.tool_calls, 3) if self.tool_calls else None
        )
        d["import_rate"] = (
            round(self.programs_importable / self.programs_written, 3)
            if self.programs_written
            else None
        )
        return d


@dataclass
class ProposerResult:
    ok: bool
    stats: SessionStats
    final_text: str = ""
    transcript_path: str = ""
    messages: list[dict] = field(default_factory=list)
    #: Names successfully written this session. The outer loop uses this rather
    #: than parsing the reply, because a session once wrote a 15k-character
    #: program that imported cleanly and was never scored: the model ran on past
    #: its code block and never emitted the trailing CANDIDATES lines, so the
    #: loop had no idea the file existed. What landed on disk is the fact; the
    #: prose is metadata about it.
    written: list[str] = field(default_factory=list)


class QwenProposer:
    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        api_key: str = DEFAULT_API_KEY,
        temperature: float = 0.7,
        max_tokens: int = 8192,
        request_timeout: float = 900.0,
        api_style: str | None = None,
        context_window: int = 131072,
    ):
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=request_timeout, max_retries=0)
        self.request_timeout = request_timeout
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_style = api_style or os.environ.get("PROPOSER_API_STYLE", "vllm")
        self.context_window = context_window
        if self.api_style not in {"vllm", "openai"}:
            raise ValueError("PROPOSER_API_STYLE must be vllm or openai")

    def run(
        self,
        system_prompt: str,
        task_prompt: str,
        transcript_path: str,
        max_turns: int = 40,
        wall_limit: float = 2400.0,
        deadline_fraction: float = 0.6,
        completion_budget: int | None = None,
        delivery_check=None,
    ) -> ProposerResult:
        """Drive the tool loop until the model stops calling tools or a cap hits.

        ``deadline_fraction`` exists because of an observed failure mode, not a
        hypothetical one. Told to prototype before committing, the model
        prototypes: one session spent 23 of 24 turns and 15 ``run_python`` calls
        exploring, then hit the cap having written nothing. The instruction was
        followed and the iteration still produced zero candidates.

        Asking more nicely in the prompt does not fix that, because the model
        cannot see how much budget it has left. So the budget is made visible:
        once this fraction of the turns is gone with no program written, a
        message is injected every turn saying how many turns remain and that
        the only acceptable next action is to write. A stop rule in the harness
        beats a request in the prompt.
        """
        os.makedirs(os.path.dirname(transcript_path) or ".", exist_ok=True)
        messages: list[dict] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task_prompt},
        ]
        from harness.session import experiment, permits_tool
        exp = experiment()
        tool_schemas = [t.schema for t in TOOLS.values() if permits_tool(t.name)
                        and (exp or t.name != "record_research")]
        stats = SessionStats()
        last_tool: str | None = None
        truncations = 0
        written: list[str] = []
        forced_phase: GenPhase | None = None
        delivery_repairs = 0
        api_repairs = 0
        evidence_repairs = 0
        delivery_dirty = False
        delivery_ok = delivery_check is None
        chars_per_token = 2.0
        started = time.time()
        final_text = ""

        with open(transcript_path, "w") as log:

            def record(kind: str, payload: dict) -> None:
                # `t` is seconds since the session began; `ts` is the absolute
                # wall clock. Relative time alone cannot be aligned against GPU
                # logs, the archive, or another session running in parallel,
                # which is what a post-hoc "where did the jump happen" analysis
                # needs.
                now = time.time()
                log.write(json.dumps({"t": round(now - started, 2),
                                      "ts": round(now, 3),
                                      "kind": kind, **payload}) + "\n")
                log.flush()

            def recover_evidence(reason):
                nonlocal forced_phase, evidence_repairs
                if (exp and evidence_repairs < 2 and max_turns - stats.turns > 2
                        and (completion_budget is None or completion_budget - stats.completion_tokens > 9000)
                        and time.time() - started < wall_limit * .8):
                    evidence_repairs += 1
                    forced_phase = PHASES['recover']
                    messages.append({'role': 'user', 'content':
                        '[harness] Bounded evidence recovery: ' + reason +
                        ' Give a concise visible conclusion, or use one necessary source/API read, prototype, '
                        'or record_research correction. Preserve the assigned control and budget. Then deliver code.'})
                    record('evidence_recovery', {'attempt': evidence_repairs, 'reason': reason})
                else:
                    forced_phase = PHASES['rescue']

            # The prompt is logged because it had to be reconstructed by hand
            # once, to answer whether a session had ever been shown a view list.
            # The full resolved configuration, not just the model name. A
            # trajectory is only comparable to another one if the settings that
            # produced it are recorded next to it.
            from harness.source_library import registry_digest
            record("start", {
                "source_registry_sha256": registry_digest(),
                "model": self.model, "max_turns": max_turns,
                "wall_limit": wall_limit,
                "deadline_fraction": deadline_fraction,
                "system_chars": len(system_prompt),
                "system_prompt_sha": hashlib.sha256(
                    system_prompt.encode()).hexdigest()[:16],
                "tools": [t["function"]["name"] for t in tool_schemas],
                "completion_budget": completion_budget,
                "phases": {k: {"max_tokens": v.max_tokens,
                               "temperature": v.temperature,
                               "thinking": v.thinking}
                           for k, v in PHASES.items()},
                "task_prompt": task_prompt,
            })

            while stats.turns < max_turns:
                if time.time() - started > wall_limit:
                    stats.stop_reason = "wall_limit"
                    break
                stats.turns += 1
                tokens_left = (completion_budget - stats.completion_tokens
                               if completion_budget is not None else 10**9)
                if tokens_left < 256:
                    stats.stop_reason = "completion_budget"
                    break

                remaining = max_turns - stats.turns
                past_deadline = stats.turns >= int(max_turns * deadline_fraction)
                recovering = forced_phase is PHASES['recover']
                if exp and not recovering and (remaining <= 3 or tokens_left <= 10000 or time.time() - started > wall_limit * .65):
                    past_deadline = True
                    forced_phase = PHASES["rescue"]
                if exp and not recovering and past_deadline and not written:
                    forced_phase = PHASES["rescue"]

                # A first draft, well before the deadline.
                #
                # Sessions were writing the entire program in their final turn --
                # median time of first write was 100% of the wall clock -- so one
                # 16,384-token block carried the whole candidate, 17% of those
                # blocks hit the cap, and a truncated block made a syntax failure
                # 12.7x more likely (0.179 against 0.014). The nudge below only
                # fires at 60% and only when nothing is written, which is too
                # late to prevent that: it asks for the final program, not a
                # draft.
                #
                # Asking for a runnable draft at a third of the budget splits the
                # cost across two blocks and, more importantly, means a
                # truncation at the end destroys a revision rather than the only
                # copy. The draft is explicitly allowed to be simple; the
                # remaining turns are for making it better, which is what the
                # turns were nominally for anyway.
                draft_at = max(5 if exp else 2, int(max_turns * 0.45 if exp else max_turns * 0.35))
                if (stats.turns == draft_at and stats.programs_written == 0
                        and not past_deadline):
                    messages.append({"role": "user", "content": (
                        f"[harness] Turn {stats.turns} of {max_turns}. Write a "
                        f"first working version of each candidate now with "
                        f"a WRITE_PROGRAM <assigned_name> marker followed by a fenced python block in your reply, even a simple one — you have "
                        f"{max_turns - stats.turns} turns left to revise it, and "
                        f"revising a written program is cheap. Sessions that "
                        f"leave all the writing to the last turn lose the "
                        f"candidate to a truncated block."
                    )})
                    record("draft_nudge", {"turn": stats.turns})

                if past_deadline and stats.programs_importable == 0:
                    nudge = (
                        f"BUDGET: {remaining} of {max_turns} turns remain and you "
                        f"have no importable programs. Stop prototyping now. Emit "
                        f"a WRITE_PROGRAM <assigned_name> marker and fenced python block for each candidate assigned in your task, using what "
                        f"you have already measured, then output the CANDIDATES "
                        f"block. An iteration that ends with no program written "
                        f"is a wasted iteration."
                    )
                    messages.append({"role": "user", "content": nudge})
                    record("nudge", {"turns_left": remaining})

                freed = trim_history(messages)
                if freed:
                    stats.history_trims += 1
                    record("trim", {"freed_chars": freed})

                if exp and stats.turns == 3:
                    messages.append({"role": "user", "content":
                        "Analyse the assigned research question now. Record a falsifiable research card with record_research. "
                        "Interpret the actual parent measurement and global recipes first. Rejected scored parents are valid controls. "
                        "State the control, expected diagnostic, and a counterexample. A printed claim is not a passed assertion. "
                        "Use CPU toy assertions, then deliver the assigned program; acknowledge unsupported mechanisms."})
                evidence_review = (exp and exp['spec'].get('research', {}).get('strategy') == 'global_local'
                                   and stats.turns == 6 and not past_deadline)
                if evidence_review:
                    messages.append({'role': 'user', 'content':
                        'Review the evidence now: distinguish measured parent outcomes from your interpretation, '
                        'compare the proposed mechanism with the global recipes, and check gradients, scale degeneracy '
                        'or a small counterexample when relevant. Explain why the chosen control isolates your change. '
                        'Keep the registered question and deliver within the remaining budget.'})
                phase = forced_phase or (PHASES['interpret'] if evidence_review else
                                         PHASES["analyse"] if exp and stats.turns == 3
                                         else choose_phase(last_tool, past_deadline))
                output_cap = min(phase.max_tokens, tokens_left, max(512, self.context_window // 3))
                if exp:
                    # Shorter requests leave room for executable feedback and avoid
                    # long generations exceeding the API deadline.
                    #
                    # Was 6,144, which is below both reasoning phases' ceilings,
                    # so it -- not `GenPhase.max_tokens` -- was the real budget
                    # for every turn in a real experiment. With thinking and the
                    # reply sharing it, `analyse` truncated 73% of the time and
                    # `interpret` 85%, discarding a mean of 11,523 and 9,277
                    # characters of reasoning respectively.
                    #
                    # 12,288 is set against measured throughput rather than the
                    # nominal rate: over 550 generations of 3,000 tokens or more,
                    # the 5th percentile is 32.8 tok/s and the longest single
                    # turn observed was 186s, so the worst case is about 375s.
                    # The low tok/s figures in the whole-session distribution are
                    # prompt processing on short turns, not generation speed.
                    # `request_timeout` is 600 to cover it.
                    output_cap = min(output_cap, 12288)
                    if not past_deadline and tokens_left > 8000:
                        output_cap = min(output_cap, tokens_left - 8000)
                    freed, fits = compact_context(messages, tool_schemas,
                        self.context_window - output_cap - 4096, chars_per_token)
                    if freed:
                        stats.history_trims += 1
                        record("context_compaction", {"freed_chars": freed})
                    if not fits:
                        stats.stop_reason = "context_budget"
                        break
                stats.phase_counts[phase.name] = stats.phase_counts.get(phase.name, 0) + 1
                if phase.thinking and self.api_style == "vllm":
                    stats.thinking_turns += 1

                _call_t0 = time.time()
                try:
                    # The rescue turn exists to get the program out after a
                    # truncation, and it fired 63 times and worked 3 of them:
                    # the other 60 answered with a tool call and burned the
                    # retry. With tools withheld the only thing it can emit is
                    # the content block it is being asked for.
                    rescuing = phase.name == "rescue"
                    # Withhold tools on the rescue turn by *omitting* the field.
                    # It used to be an empty list, which vLLM rejects with a 400
                    # ("tools must not be an empty array") -- that killed the
                    # session outright rather than merely failing the rescue, and
                    # it is why the first validation round ended on an api_error.
                    #
                    # The turn exists to get the program out after a truncation:
                    # it fired 63 times and worked 3 of them, because the other
                    # 60 answered with a tool call and burned the retry.
                    _req = dict(
                        model=self.model,
                        messages=messages,
                        temperature=phase.temperature,
                        max_tokens=output_cap,
                    )
                    if self.api_style == "vllm":
                        _req["extra_body"] = {
                            "chat_template_kwargs": {"enable_thinking": phase.thinking}
                        }
                    if not rescuing or exp:
                        # Omitted entirely on the rescue turn. Passing an empty
                        # list is a 400 from vLLM, and an empty list was what the
                        # first validation round sent.
                        available = tool_schemas
                        if phase.name == 'recover':
                            allowed = {'read_file', 'read_source', 'read_knowledge', 'run_python', 'record_research'}
                            available = [t for t in available if t['function']['name'] in allowed]
                        if exp and rescuing:
                            from harness.research import ResearchStore
                            from harness.session import CURRENT, ROOT
                            has_card = bool(ResearchStore(ROOT).get("cards", CURRENT.get()))
                            available = [] if has_card else [t for t in available if t["function"]["name"] == "record_research"]
                            if has_card:
                                _req["messages"] = final_delivery_messages(messages,
                                    ResearchStore(ROOT).get("cards", CURRENT.get()), CURRENT.get(),
                                    int((self.context_window - output_cap - 4096) * chars_per_token),
                                    strict_control=(ResearchStore(ROOT).get('assignments', CURRENT.get()) or {}).get('mode') == 'controlled')
                                record("delivery_projection", {"candidate": CURRENT.get(), "chars": context_chars(_req['messages'], [])})
                            messages.append({"role": "user", "content":
                                "Final delivery phase: the research card is already stored. "
                                "Emit WRITE_PROGRAM and the complete fenced python program now. "
                                "No more prototype or file-existence checks; writing the content block creates the file."
                                if has_card else
                                "Final delivery phase: record the concise research card now, then deliver the complete WRITE_PROGRAM block."})
                        if available:
                            _req["tools"] = available
                            _req["tool_choice"] = "auto"
                    _req["timeout"] = max(.1, min(self.request_timeout, wall_limit - (time.time() - started)))
                    resp = self.client.chat.completions.create(**_req)
                except Exception as exc:  # noqa: BLE001 - the loop must survive it
                    stats.stop_reason = f"api_error: {type(exc).__name__}: {exc}"
                    # A response lost to a timeout/parser error has unknown cost.
                    # Charge the requested maximum instead of granting a free retry.
                    stats.completion_tokens += output_cap
                    stats.unknown_completion_tokens += output_cap
                    record("api_error", {"error": str(exc)[:800], "charged_completion_tokens": output_cap})
                    transient = isinstance(exc, (APITimeoutError, APIConnectionError)) or getattr(exc, "status_code", None) in {408, 429, 500, 502, 503, 504}
                    retry_budget = (completion_budget is None or completion_budget - stats.completion_tokens >= 256)
                    if exp and api_repairs < 1 and transient and retry_budget and stats.turns < max_turns and time.time()-started < wall_limit:
                        api_repairs += 1
                        stats.api_retries += 1
                        forced_phase = PHASES["rescue"]
                        messages.append({"role": "user", "content":
                            "The previous API request failed; no tool calls from it were executed. "
                            "Its full requested token allowance was charged. Continue from existing evidence "
                            "and deliver the assigned research card and program within the remaining budget."})
                        record("api_retry", {"attempt": api_repairs, "phase": "rescue"})
                        continue
                    break

                if resp.usage:
                    stats.prompt_tokens += resp.usage.prompt_tokens or 0
                    stats.completion_tokens += resp.usage.completion_tokens or 0
                    if resp.usage.prompt_tokens:
                        observed = context_chars(_req["messages"], _req.get("tools", [])) / resp.usage.prompt_tokens
                        chars_per_token = min(chars_per_token, max(.5, observed / 1.15))
                else:
                    stats.completion_tokens += output_cap

                choice = resp.choices[0]
                msg = choice.message
                reasoning = getattr(msg, "reasoning", None) or getattr(
                    msg, "reasoning_content", None
                )
                record("assistant", {
                    "turn": stats.turns,
                    "phase": phase.name,
                    "thinking": phase.thinking if self.api_style == "vllm" else None,
                    "thinking_control": "chat_template" if self.api_style == "vllm" else "backend_default",
                    # The resolved sampling parameters, so a turn can be replayed
                    # and so "which phase was it in" is answerable without
                    # re-deriving the phase rules.
                    "max_tokens": output_cap,
                    "temperature": phase.temperature,
                    # Per-turn cost and latency. Only the session totals were
                    # recorded before, which cannot show where a session spent
                    # its budget or where it slowed down.
                    "latency_s": round(time.time() - _call_t0, 2),
                    "prompt_tokens": (resp.usage.prompt_tokens or 0) if resp.usage else None,
                    "completion_tokens": (resp.usage.completion_tokens or 0) if resp.usage else None,
                    "history_msgs": len(messages),
                    "finish_reason": choice.finish_reason,
                    # Generous, because the diagnosis for a missing write lives
                    # at the end of the reply and a 4k cap hid it once.
                    "content_chars": len(msg.content or ""),
                    "content": (msg.content or "")[:20000],
                    "reasoning_chars": len(reasoning or ""),
                    "n_tool_calls": len(msg.tool_calls or []),
                })

                # Large payloads arrive here rather than through tool arguments;
                # see extract_content_writes for why.
                write_failed = False
                tool_failed = False
                for marker, wname, body in extract_content_writes(msg.content or ""):
                    writer = CONTENT_WRITERS.get(marker)
                    if writer is None:
                        res = f"ERROR: no handler for {marker}"
                    else:
                        try:
                            res = writer(wname, body)
                        except Exception as exc:  # noqa: BLE001
                            res = f"ERROR: {type(exc).__name__}: {exc}"
                    stats.content_writes += 1
                    write_failed = not str(res).startswith('WROTE') or 'imports cleanly' not in str(res)
                    delivery_dirty = not write_failed
                    if write_failed:
                        delivery_ok = False
                    if str(res).startswith("WROTE") and wname not in written:
                        # A session that writes the same name twice — revising
                        # its own file — must not enqueue it twice. It did once,
                        # and the second scoring matched the first's fingerprint,
                        # so the archive recorded the candidate as a duplicate
                        # of itself.
                        written.append(wname)
                    stats.programs_written += 1
                    # Both branches used to increment, which pinned import_rate
                    # to 1.0 in 180 of 198 sessions and hid a 20% syntax-failure
                    # rate that only surfaced when the archive was audited by
                    # hand. A health metric that cannot report ill health is
                    # worse than no metric: it is a metric that says "fine".
                    if res.startswith("WROTE") and "imports cleanly" in res:
                        stats.programs_importable += 1
                    record("content_write", {"marker": marker, "name": wname,
                                             "body_chars": len(body),
                                             "result": res[:1200]})
                    messages.append({"role": "user",
                                     "content": f"[harness] {res}"})

                # Reasoning is deliberately not echoed back: vLLM strips it from
                # content, and replaying it as content would confuse the parser
                # on the next turn.
                assistant_msg: dict = {"role": "assistant", "content": msg.content or ""}
                if msg.tool_calls:
                    # Hosted backends can require opaque tool-call metadata on
                    # the next turn (for example Gemini thought signatures).
                    assistant_msg["tool_calls"] = [
                        tc.model_dump(exclude_none=True) for tc in msg.tool_calls
                    ]
                    for tc_copy in assistant_msg["tool_calls"]:
                        try:
                            json.loads(tc_copy["function"]["arguments"])
                        except (ValueError, TypeError):
                            # vLLM parses prior arguments while rendering its template.
                            # The invalid original remains in the audit log/tool error.
                            tc_copy["function"]["arguments"] = "{}"
                messages.append(assistant_msg)

                for tc in msg.tool_calls or []:
                    stats.tool_calls += 1
                    _tool_t0 = time.time()
                    name, args = tc.function.name, tc.function.arguments
                    last_tool = name
                    result = dispatch(name, args)
                    if result.startswith(("ERROR:", "REFUSED:")):
                        stats.tool_call_errors += 1
                    if name == "write_program":
                        delivery_dirty = True
                        stats.programs_written += 1
                        if result.startswith("WROTE"):
                            try:
                                wname = json.loads(args)["name"]
                                if wname not in written:
                                    written.append(wname)
                            except (ValueError, KeyError, TypeError):
                                pass
                        if result.startswith("WROTE") and "imports cleanly" in result:
                            stats.programs_importable += 1
                    record("tool", {"turn": stats.turns, "latency_s": round(time.time() - _tool_t0, 3),
                                    "name": name, "arg_chars": len(args), "arguments": args[:6000], "result": result[:4000]})
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
                    if exp and result.startswith(("ERROR:", "REFUSED:")):
                        tool_failed = True
                        recover_evidence('The tool or card contract failed; correct its arguments without bypassing policy.')

                if delivery_check and written and delivery_dirty:
                    delivery_dirty = False
                    delivery_ok, check_output = delivery_check(written)
                    stats.delivery_checks += 1
                    record("delivery_check", {"ok": delivery_ok, "result": check_output[:4000]})
                    if not delivery_ok:
                        stats.delivery_failures += 1
                        if stats.delivery_failures >= 3:
                            stats.stop_reason = "delivery_failed"
                            break
                        messages.append({"role": "user", "content":
                            "The written candidate failed its executable contract. Repair and WRITE_PROGRAM again; "
                            "do not disable a gate or claim success without a passed check.\n" + check_output[:4000]})
                        recover_evidence('The executable contract failed; use the failing function and stage to choose the repair.')
                        continue

                if exp and write_failed:
                    if delivery_repairs >= 2:
                        stats.stop_reason = 'invalid_program'
                        break
                    delivery_repairs += 1
                    recover_evidence('The saved source is not a runnable PROGRAM. Correct the import/export before GPU work.')
                    continue

                if phase.name == 'recover':
                    if not tool_failed:
                        forced_phase = None if msg.tool_calls else PHASES['rescue']
                    if not msg.tool_calls:
                        record('analysis_conclusion', {'content': (msg.content or '')[:3000]})
                    continue

                if not msg.tool_calls:
                    # `length` means the budget ran out mid-sentence, not that
                    # the model was finished. Treating it as completion silently
                    # discards the session — one run lost a whole slot this way,
                    # ending at turn 9 of 22 with an empty message and nothing
                    # written. So a truncated turn is retried with the full
                    # budget instead of ended.
                    if choice.finish_reason == "length" and truncations < 3:
                        truncations += 1
                        stats.truncated_turns += 1
                        messages.pop()  # drop the half-finished assistant turn
                        recover_evidence('The analysis was truncated and its hidden reasoning is unavailable. '
                                         'State only supported conclusions and any missing evidence explicitly.')
                        record("truncated", {
                            "at_phase": phase.name,
                            "max_tokens": phase.max_tokens,
                            "retry_with": forced_phase.max_tokens,
                        })
                        continue

                    if exp and delivery_repairs < 2:
                        from harness.research import ResearchStore
                        from harness.session import CURRENT, ROOT
                        card = ResearchStore(ROOT).get("cards", CURRENT.get())
                        if not written or not card:
                            delivery_repairs += 1
                            forced_phase = PHASES["rescue"]
                            messages.append({"role": "user", "content":
                                "Delivery is incomplete. Use record_research with its exact schema (one short sentence per field), "
                                "and emit WRITE_PROGRAM followed by the assigned name and a fenced python program. "
                                "Both are required. Do not emit raw XML tool calls. No more browsing is needed."})
                            record("delivery_repair", {"attempt": delivery_repairs, "has_card": bool(card), "written": written})
                            continue
                    final_text = msg.content or ""
                    stats.stop_reason = (choice.finish_reason or "stop") if delivery_ok else "delivery_failed"
                    break

                if not exp:
                    forced_phase = None
            else:
                stats.stop_reason = "max_turns"

            stats.wall_seconds = time.time() - started
            record("end", stats.to_dict())

        return ProposerResult(
            written=written,
            ok=bool(stats.programs_importable) and delivery_ok,
            stats=stats,
            final_text=final_text,
            transcript_path=transcript_path,
            messages=messages,
        )
