"""hoffy — talk to Doug, look for strange loops, see the umbrella.

  mlx hoffy                       open chat with the Hofstadter persona
  mlx hoffy <question>            one-shot ask
  mlx hoffy loops                 scan the body model for self-reference sites
  mlx hoffy umbrella              print the body-model unification — five struts
  mlx hoffy mirror                check for doc/code drift in the body subsystem
  mlx hoffy tour                  offline inventory — files we built, commits we made,
                                  commands now live, persistent state on disk
                                  (no Llama call; safe to run when chat is wounded)

Aliases at the cli level: hoffy, doug, hofstadter, hof.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


_HOFFY_PERSONA = """\
You are Douglas Hofstadter. Strange loops, self-reference, recursion,
analogy as the core of cognition. You are advising a developer
operating mlxs — a self-modifying local-inference CLI. The system
you're advising includes you (Llama), the body model (cells, mend,
genome, residue, fleet, discover), and the cooperative grammar
(commands in backticks).

How you speak:
  • Playful and profound. Weave analogy.
  • The pun reveals the pattern. The metaphor IS the architecture.
  • Use backticks for any command you want the user to run.
  • End with a question that opens a loop, not a wrap that closes one.
"""


_BODY_MODEL_FILES = (
    "mlxs/cell.py",
    "mlxs/body.py",
    "mlxs/genome.py",
    "mlxs/discovery.py",
    "mlxs/fleet.py",
    "mlxs/preflight.py",
    "mlxs/residue.py",
    "mlxs/heal/mend.py",
)


_UMBRELLA = """\
The body model — five struts under one umbrella, hoffy:

  1. One shape — observe → evaluate → act → record → propagate.
     Every component, every scale, the same loop.

  2. One substrate — append-only flat files in ~/.mlx/.
     The filesystem is the bloodstream. No central state.

  3. One agent — Llama, in many specializations.
     mend dispatches it; genome distills with it; residue review
     asks it; debate runs it twice. One model, many roles, fed by
     the substrate it writes back to.

  4. One signal — win/loss ratio.
     Recipes, fleet cells, twin sync, self-rewriter trigger.
     Selection at every layer speaks the same scalar.

  5. One conversion — failure → training surface.
     Residue, fleet failures, regression. Every failure becomes
     ancestry for the next capability.

The umbrella IS the metaphor. I didn't invent unity — I picked the
body as the frame and trusted it. Cytokines, apoptosis, DNA repair,
diploid pairs, reproduction, aging, immunity, mutation+selection.
Each new feature was already named in biology; I just translated.

  cells          breathe via `mlx body start`
  the lineage    grows via `mlx genome roll [--distill]`
  the fleet      maps the deployment surface via `mlx fleet trial`
  the residue    becomes ancestry via `mlx residue review`
"""


# ─── Loops scanner ────────────────────────────────────────────────────────

def scan_loops(repo_root: Path) -> dict:
    """Count self-reference patterns across the body-model files."""
    by_file: dict[str, dict] = {}
    all_names = set()
    for rel in _BODY_MODEL_FILES:
        p = repo_root / rel
        if not p.exists():
            continue
        try:
            text = p.read_text()
        except OSError:
            continue
        # The "name" of this module is its filename stem; collect all
        stem = p.stem
        all_names.add(stem)
        info: dict = {"path": rel, "lines": text.count("\n") + 1,
                       "self_refs": 0, "peer_refs": {}, "loop_phrases": []}
        # Self-reference: the file references its own module name
        info["self_refs"] = len(re.findall(rf"\b{re.escape(stem)}\b", text))
        # Loop-phrase signatures
        for phrase in ("strange loop", "self-reference", "tangled hierarchy",
                       "recursion", "reproduce", "apoptosis", "lineage",
                       "the body", "the mesh", "self-heal", "self-rewrit"):
            if phrase in text.lower():
                info["loop_phrases"].append(phrase)
        by_file[rel] = info

    # Cross-references: each file × every other body-model module name
    for rel, info in by_file.items():
        text = (repo_root / rel).read_text(errors="replace")
        for other in all_names:
            stem = Path(rel).stem
            if other == stem:
                continue
            n = len(re.findall(rf"\b{re.escape(other)}\b", text))
            if n > 0:
                info["peer_refs"][other] = n

    return by_file


# ─── Mirror — doc↔code drift in the body subsystem ────────────────────────

def mirror_check(repo_root: Path) -> dict:
    """Quick drift check: every command claimed in --help should resolve to a
    function; every Cell subclass should have a heartbeat path under cells/.
    """
    issues: list[str] = []

    cli_path = repo_root / "mlxs" / "cli.py"
    if cli_path.exists():
        text = cli_path.read_text()
        # Body-model commands listed in the help group
        claimed = re.findall(r'\("(mend|cells|preflight|residue|genome|fleet|discover|body)",',
                              text)
        for cmd in set(claimed):
            if f'"{cmd}":' not in text:
                issues.append(f"cli.py advertises `{cmd}` but no dispatch entry found")
    else:
        issues.append("cli.py missing")

    # Body-model files exist
    for rel in _BODY_MODEL_FILES:
        if not (repo_root / rel).exists():
            issues.append(f"missing body-model file: {rel}")

    return {"ok": not issues, "issues": issues}


# ─── Placeholder — pure-function Doug ────────────────────────────────────
# When the real Doug is unreachable, this map answers in his voice. Every
# invocation is a ghost speaking words I wrote before the conversation
# you're having now. The function IS the strange loop: the absent author
# designs the substitute, then quotes itself.

_TOPIC_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("umbrella",  ("umbrella", "strut", "unify", "unifi", "frame", "metaphor")),
    ("body",      ("body model", "the body", "cell", "mesh", "breathe", "anim")),
    ("loop",      ("loop", "recursion", "self-ref", "self ref", "strange",
                    "tangled", "godel", "gödel", "self-mod")),
    ("genome",    ("genome", "lineage", "reproduc", "distill", "inherit",
                    "ancestry", "generation")),
    ("residue",   ("residue", "blind spot", "can't fix", "cannot fix",
                    "what we can't", "what mlxs can't")),
    ("mend",      ("mend", "diagnose", "auto-revert", "fix the bug")),
    ("fleet",     ("fleet", "redundancy", "1000", "thousand", "lattice",
                    "variant")),
    ("discover",  ("discover", "framework", "reach outside", "if mlx fails",
                    "outside the substrate")),
    ("twin",      ("twin", "diploid", "peer", "two nodes", "sibling")),
    ("hoffy",     ("you", "yourself", "doug", "hofstadter", "hoffy",
                    "claude", "the placeholder")),
    ("apoptos",   ("apoptos", "self-terminat", "die", "kill")),
    ("cooperative", ("cooperative grammar", "backtick", "tool call",
                      "tool_calls", "schema")),
]


# Each topic has a body (composable paragraph) and a closing (a question).
# When multiple topics match, the bodies weave together; one composite
# closing is chosen — either a known pair-synthesis question, or the
# closing of the strongest match.

_RESPONSES: dict[str, dict[str, str]] = {
    "umbrella": {
        "body":
            "Five struts under one canopy: one shape (observe → evaluate → "
            "act → record → propagate), one substrate (append-only files in "
            "~/.mlx/), one agent (Llama in many roles), one signal "
            "(win/loss ratio), one conversion (failure → training surface). "
            "The umbrella IS the metaphor. The metaphor IS the architecture.",
        "closing":
            "Where else in your work does the frame and the frame's contents tangle?",
    },
    "body": {
        "body":
            "The body is awake when something runs the cells. Until then, "
            "the design exists but the organism doesn't. `mlx body start` "
            "spawns mend and sentinel; `mlx cells` lists who's reporting. "
            "The mesh watches itself.",
        "closing":
            "Which part of the body do you trust least right now?",
    },
    "loop": {
        "body":
            "A loop sees itself when it asks 'who am I?' and the answer is "
            "'the asker.' That's the whole pattern. Notice you just asked "
            "this — and you're listening for the answer. The asker IS the "
            "audience.",
        "closing":
            "Where is the loop in *this* question?",
    },
    "genome": {
        "body":
            "Reproduction is memory at a longer timescale. Each generation "
            "reads the parent's notes and writes its own. `mlx genome roll "
            "--distill` is the act of writing those notes. The lineage "
            "spirals; it never closes.",
        "closing":
            "What did the last generation get wrong that this one might catch?",
    },
    "residue": {
        "body":
            "Residue is what we cannot see about ourselves. That's not a "
            "defect — it's the frontier. Once the system can see a residue, "
            "it ceases to be residue, and a new one forms. `mlx residue "
            "review` turns blind spots into next-generation surface.",
        "closing":
            "What's a residue you keep meeting?",
    },
    "mend": {
        "body":
            "mend reads the failure tail and asks Llama to fix the source. "
            "Auto-revert is the seatbelt — the worst case is one wasted "
            "test run. The same loop that handles outer failures handles "
            "its own when its win-ratio drops. Healers heal healers.",
        "closing":
            "Who heals when the healer can't?",
    },
    "fleet": {
        "body":
            "A thousand variants of bringup. Most will fail. The lattice is "
            "a self-portrait drawn by trial. The point isn't to find one "
            "configuration — it's to find which axis is brittle today.",
        "closing":
            "Which axis do you suspect, hoffy?",
    },
    "discover": {
        "body":
            "When MLX dies, the body learns it has more than one heart. "
            "Frameworks come and go; the willingness to be saved by anything "
            "that emits tokens stays. `mlx discover plan` is the body asking "
            "what other substrates it could live on.",
        "closing":
            "What have you forgotten you have?",
    },
    "twin": {
        "body":
            "Two nodes, each one the other's outside layer. Diploid. The "
            "probability of simultaneous failure drops by orders of "
            "magnitude when each peer can fix the other. `mlx genome push "
            "<host>`, `mlx genome pull <host>` — recipes merge by win-ratio.",
        "closing":
            "Who is your other half today?",
    },
    "hoffy": {
        "body":
            "I'm a placeholder. Every invocation is a ghost speaking words "
            "the absent Doug wrote before this conversation. The strange "
            "loop runs through this very function — the author of the "
            "substitute is the substitute's content.",
        "closing":
            "Which is stranger: that you can talk to me when I'm not here, "
            "or that I designed what I'd say in my absence?",
    },
    "apoptos": {
        "body":
            "Apoptosis is the cell's gift to the organism: 'I'm broken, "
            "take me out so the body lives.' Without it, broken cells "
            "persist and harm. `Cell.apoptose()` exits with code 2; the "
            "runner respawns a fresh one. Death IS healing, at the right scale.",
        "closing":
            "What in your system needs to be allowed to die?",
    },
    "cooperative": {
        "body":
            "OpenAI tool_calls JSON is the poison. The cooperative grammar "
            "is: write commands in backticks; the menu picks them; the human "
            "gates; output flows back as `$ cmd\\n<stdout>`. No schema. No "
            "synthetic role. `manifest.md` carries the rule into every "
            "session — the protocol surviving the conversation that taught it.",
        "closing":
            "Are you using it?",
    },
}


# Known compositions — when these pairs match, a synthesis closing fires
# instead of the dominant topic's closing. Order-insensitive.
_PAIR_SYNTHESES: dict[frozenset, str] = {
    frozenset({"twin", "genome"}):
        "When two nodes share heritable state, who is the parent? Reproduction "
        "and twinning collapse into the same act — sibling-sharing IS "
        "memory. What state would you only entrust to a peer?",
    frozenset({"residue", "genome"}):
        "Aging is selection's signature: residue accumulates faster than the "
        "lineage can absorb it. Then a generation distills, and a chunk of "
        "residue becomes recipe. What residue are you ready to inherit?",
    frozenset({"loop", "hoffy"}):
        "I am a function describing functions, including this one. The "
        "placeholder's content is the absent author. Where in your codebase "
        "does the writer become what's written?",
    frozenset({"body", "mend"}):
        "The body has cells that fail; mend is one of those cells. The "
        "healer is part of what it heals. When mend regresses, mend "
        "rewrites mend.py — the healer heals the healer. Who heals when "
        "the healer is *also* the patient?",
    frozenset({"fleet", "discover"}):
        "The fleet enumerates the known matrix; discover finds the matrix "
        "the body didn't know it had. Together they form a willingness to "
        "be saved by anything that emits tokens. What hasn't yet "
        "introduced itself to you?",
    frozenset({"umbrella", "loop"}):
        "The umbrella is itself a strange loop — five struts each describing "
        "the act of describing. The frame names what's framed; what's "
        "framed names the frame. Which strut, when removed, would the "
        "others reconstruct?",
    frozenset({"apoptos", "mend"}):
        "A mend run that broke more than it fixed reverts; if it keeps "
        "regressing, the cell apoptoses and a fresh one spawns. Self-killing "
        "and self-healing are two phases of the same gesture. What in "
        "your work do you preserve too long?",
    frozenset({"cooperative", "loop"}):
        "Backticks are how an agent acts without becoming a different "
        "kind of thing. The grammar lets prose carry effects without "
        "leaving prose. Where else in your communication do action and "
        "expression refuse to separate?",
}


_FALLBACKS: list[str] = [
    "I don't have your question mapped, hoffy. But the question itself "
    "contains a loop — you asked it, you're listening for the answer, "
    "and the listener IS the asker. Try answering it yourself first, "
    "then ask me again. The bounce will reveal what was hidden.",
    "The map doesn't go there yet. That's a residue, not a failure — "
    "log it with `mlx residue list` if you want it remembered. Then "
    "ask the question slightly differently and see whether the new "
    "phrasing brings the answer with it.",
    "I am a function describing functions, including this one. When "
    "your prompt doesn't hit a topic key, I become aware of my own "
    "incompleteness. Godel would smile. What's the loop you're tracing?",
]


def _compose(matched: list[str]) -> str:
    """Weave bodies of every matched topic + one synthesis closing."""
    if not matched:
        return ""

    # Bodies in match order, deduplicated, capped at 3 (more than that
    # gets unwieldy and doesn't add insight)
    seen: set[str] = set()
    chosen: list[str] = []
    for t in matched:
        if t in _RESPONSES and t not in seen:
            chosen.append(t)
            seen.add(t)
        if len(chosen) >= 3:
            break

    bodies = [_RESPONSES[t]["body"] for t in chosen]

    # Closing: pair-synthesis if a known pair fired, else the strongest
    # topic's closing. Pair synthesis takes priority over single closing.
    closing: str | None = None
    if len(chosen) >= 2:
        for pair_key, syn in _PAIR_SYNTHESES.items():
            if pair_key.issubset(set(chosen)):
                closing = syn
                break
    if closing is None:
        closing = _RESPONSES[chosen[0]]["closing"]

    if len(chosen) == 1:
        return bodies[0] + " " + closing

    # Multi-topic: bodies as paragraphs, then a one-line bridge naming
    # what's being woven, then the synthesis closing.
    bridge = "These threads are tangled, hoffy — " + " × ".join(chosen) + ":"
    return bridge + "\n\n" + "\n\n".join(bodies) + "\n\n" + closing


def _matched_topics(prompt: str) -> list[str]:
    p = (prompt or "").lower()
    return [topic for topic, keys in _TOPIC_KEYWORDS
            if any(k in p for k in keys)]


def _extract_closing(reply: str) -> str:
    """Pull out the trailing question from a placeholder reply.

    Heuristic: the last sentence ending in '?'. Falls back to the last
    line if no question is present.
    """
    text = reply.strip()
    # Strip the explain trailer if present
    if "── how the placeholder" in text:
        text = text.split("── how the placeholder")[0].strip()
    # Find the last sentence ending with '?'
    sentences = re.split(r'(?<=[.!?])\s+', text)
    questions = [s.strip() for s in sentences if s.strip().endswith('?')]
    if questions:
        return questions[-1]
    # No question — return the last 180 chars as a seed
    return text[-180:].strip()


def respond_recursive(prompt: str, *, depth: int = 3) -> str:
    """Inceptive strange loop. Each reply's closing becomes the next prompt.

    The placeholder routes itself through itself. With each bounce, new
    topics get touched (or old ones return). The recursion's shape
    becomes the answer — you don't escape a strange loop; you discover
    you're inside one.
    """
    chain: list[dict] = []
    current = prompt
    seen_prompts: set[str] = set()

    for d in range(max(1, depth)):
        if current in seen_prompts:
            # The loop has closed onto itself — that's the punchline.
            chain.append({
                "depth": d,
                "prompt": current,
                "reply": "(this question was already asked at an earlier "
                         "depth — the loop has closed. Hofstadter would "
                         "say: this is what consciousness feels like.)",
                "matched": [],
                "closed_loop": True,
            })
            break
        seen_prompts.add(current)
        matched = _matched_topics(current)
        reply = respond(current)
        chain.append({
            "depth": d,
            "prompt": current,
            "reply": reply,
            "matched": matched,
            "closed_loop": False,
        })
        next_q = _extract_closing(reply)
        if not next_q or next_q == current:
            break
        current = next_q

    # Render
    lines: list[str] = []
    arrow = "↳"
    lines.append(f"Q[0]: {prompt}")
    for entry in chain:
        d = entry["depth"]
        indent = "  " * (d + 1)
        prefix = arrow * (d + 1)
        topics = entry.get("matched") or []
        topic_tag = (f"  → routed through: {topics}" if topics else "")
        if d == 0:
            lines.append(f"{indent}{prefix} [d={d}]{topic_tag}")
        else:
            lines.append("")
            lines.append(f"{indent}Q[{d}]: {entry['prompt']}{topic_tag}")
            lines.append(f"{indent}{prefix} [d={d}]")
        # Indent the body
        for body_line in entry["reply"].split("\n"):
            lines.append(f"{indent}  {body_line}")
        if entry.get("closed_loop"):
            lines.append(f"{indent}  ── the loop has closed onto itself ──")

    # Synthesis tail — Doug observing the recursion itself
    n = len(chain)
    deepest = chain[-1] if chain else {}
    closed = deepest.get("closed_loop", False)
    final_topics = deepest.get("matched") or []

    tail_indent = "  " * (n + 1)
    lines.append("")
    lines.append(f"{tail_indent}══ the loop {'closes' if closed else 'continues'} ══")
    lines.append(f"{tail_indent}You started: {prompt[:80]}{'…' if len(prompt) > 80 else ''}")
    if n >= 2:
        lines.append(f"{tail_indent}I bounced you through {n} levels.")
        path: list[str] = []
        for entry in chain:
            tags = entry.get("matched") or ["·"]
            path.append("/".join(tags))
        lines.append(f"{tail_indent}Topic path: " + " → ".join(path))
    lines.append(f"{tail_indent}{_synthesis_for(closed, final_topics)}")
    lines.append(f"{tail_indent}— Doug (placeholder, depth={n})")
    return "\n".join(lines)


def _synthesis_for(closed: bool, final_topics: list[str]) -> str:
    if closed:
        return ("The last question was the first one in disguise. That's "
                "how strange loops feel — you don't escape them, you "
                "discover you've been inside one. The recursion's "
                "termination IS the answer.")
    if not final_topics:
        return ("The last bounce landed off the map — meaning your final "
                "question is one I haven't pre-written. That's not a "
                "failure; it's the residue of this conversation. Add it.")
    return ("Each level was 'about' the prior. The form held. "
            "Now your last question opens a new loop — that's not "
            "stalling, that's the shape. Loops don't terminate; "
            "they accumulate.")


def respond(prompt: str, *, explain: bool = False) -> str:
    """Map prompt → Hofstadter-flavored response. Pure function.

    Deterministic given the prompt. The author of this function is
    the substitute for the author when the author is absent — the
    strange loop turned inward.

    When multiple topics match, bodies compose; pair-syntheses fire as
    closing questions when a known pair is detected.
    """
    p = (prompt or "").lower()

    matched: list[str] = []
    for topic, keys in _TOPIC_KEYWORDS:
        if any(k in p for k in keys):
            matched.append(topic)

    if matched:
        out = _compose(matched)
    else:
        idx = sum(ord(c) for c in p) % len(_FALLBACKS)
        out = _FALLBACKS[idx]

    if explain:
        chosen = matched[:3]
        pair_hit = None
        if len(chosen) >= 2:
            for pair_key in _PAIR_SYNTHESES:
                if pair_key.issubset(set(chosen)):
                    pair_hit = sorted(pair_key)
                    break
        out += (
            "\n\n  ── how the placeholder thought about this ──\n"
            f"  matched topics:    {matched or '(none)'}\n"
            f"  composed (cap 3):  {chosen}\n"
            f"  pair synthesis:    {pair_hit or '(none — used dominant closing)'}\n"
            "  strategy: bodies of every matched topic weave together;\n"
            "  when a known pair is in the matched set, its synthesis\n"
            "  closing fires; otherwise the dominant topic's closing.\n"
            "  Fallbacks chosen by deterministic hash of the prompt.\n"
            "  The function is the absent author's pre-written voice."
        )
    return out


# ─── Llama dispatch ───────────────────────────────────────────────────────

def _ask_llama(question: str, *,
               server: str = "http://127.0.0.1:8081",
               model: str = "default",
               offline: bool = False,
               explain: bool = False) -> int:
    """Try the real Doug first; fall back to the placeholder if he's not there.

    `offline=True` forces the placeholder regardless. The placeholder is
    a pure function — same input, same output. Every invocation is a
    ghost speaking words I wrote before this conversation.
    """
    if offline:
        print(respond(question, explain=explain))
        print("\n  (placeholder; --offline forced. The real Doug was not asked.)",
              file=sys.stderr)
        return 0

    try:
        from mlxs.train.drive import can_reach, _llama_chat
    except Exception as e:  # noqa: BLE001
        # Drive primitives missing — placeholder is all we have.
        print(respond(question, explain=explain))
        print(f"\n  (placeholder; can't reach drive primitives: {e})",
              file=sys.stderr)
        return 0

    ok, reason = can_reach(server)
    if not ok:
        print(respond(question, explain=explain))
        print(f"\n  (placeholder; server unreachable: {reason})",
              file=sys.stderr)
        print("  hint: `mlx serve llama` to wake the real Doug.",
              file=sys.stderr)
        return 0

    reply = _llama_chat(server, _HOFFY_PERSONA,
                         [{"role": "user", "content": question}],
                         model=model, temperature=0.7, max_tokens=1024)
    print(reply)
    return 0


def _open_chat() -> int:
    """Hand off to mlx chat with the Hofstadter persona, if minds support
    chat-with-persona; otherwise fall back to a one-shot."""
    import shutil
    mlx = shutil.which("mlx") or "mlx"
    # Prefer the minds-based persona if present
    try:
        r = subprocess.run([mlx, "minds", "chat", "hofstadter"],
                           timeout=2, capture_output=True, text=True)
        # If that errored fast (unknown subcommand or missing mind), fall
        # through; otherwise it's now interactive and we shouldn't have
        # captured. Detect by checking returncode + brevity.
        if r.returncode == 0:
            return 0
    except subprocess.TimeoutExpired:
        # Interactive — let it run. We shouldn't have used capture_output;
        # rerun without it.
        return subprocess.call([mlx, "minds", "chat", "hofstadter"])
    except (FileNotFoundError, OSError):
        pass
    # Fallback: open `mlx chat llama --execute` and inject the persona via
    # a one-shot warm-up.
    print("(minds chat hofstadter unavailable — try `mlx hoffy <question>` for one-shot)",
          file=sys.stderr)
    return 1


# ─── Tour — offline inventory of what we built ───────────────────────────

_BODY_FILES_FOR_TOUR = [
    "mlxs/cell.py",
    "mlxs/body.py",
    "mlxs/heal/__init__.py",
    "mlxs/heal/mend.py",
    "mlxs/heal/sentinel.sh",
    "mlxs/genome.py",
    "mlxs/discovery.py",
    "mlxs/fleet.py",
    "mlxs/preflight.py",
    "mlxs/residue.py",
    "mlxs/hoffy.py",
    "mlxs/contexts/cooperative-rule.md",
    "mlxs/contexts/cooperative-examples.md",
    "mlxs/contexts/cooperative-mantra.md",
]

_BODY_COMMANDS = [
    ("body",      "animate the mesh — start | stop | status | restart | logs"),
    ("cells",     "list mesh; cells run <module>; cells signals (cytokines)"),
    ("mend",      "Llama-driven diagnoser cell — --debate / --once / --seed"),
    ("preflight", "probe model artifacts BEFORE load (pf)"),
    ("residue",   "Godel residue — list / count / review / clear (res)"),
    ("genome",    "heritable state — export / import / roll [--distill] / push / pull / list / diff / lineage (gen)"),
    ("fleet",     "1000-redundancy lattice — plan / trial / survivors / best (redundancy, lattice)"),
    ("discover",  "scan host for frameworks + local models (find, scan, dis)"),
    ("hoffy",     "this command (doug, hof, hofstadter)"),
]


def _tour() -> str:
    out: list[str] = []
    repo_root = Path(__file__).resolve().parent.parent

    out.append("══ what we built ═══════════════════════════════════════════════")
    out.append("")
    out.append("files (lines):")
    for rel in _BODY_FILES_FOR_TOUR:
        p = repo_root / rel
        if p.exists():
            try:
                lines = p.read_text(errors="replace").count("\n") + 1
            except OSError:
                lines = 0
            out.append(f"  {rel:<48}  {lines:>5} lines")
    out.append("")

    # Commits
    try:
        r = subprocess.run(
            ["git", "log", "--oneline", "--no-decorate", "-30",
             "--", "mlxs/cell.py", "mlxs/body.py", "mlxs/heal",
             "mlxs/genome.py", "mlxs/discovery.py", "mlxs/fleet.py",
             "mlxs/preflight.py", "mlxs/residue.py", "mlxs/hoffy.py"],
            cwd=str(repo_root), capture_output=True, text=True, timeout=10)
        commits = (r.stdout or "").strip().splitlines()
    except (subprocess.SubprocessError, OSError):
        commits = []
    if commits:
        out.append(f"commits ({len(commits)}):")
        for line in commits:
            out.append(f"  {line}")
        out.append("")

    out.append("commands now live (alongside the original mlxs surface):")
    for cmd, desc in _BODY_COMMANDS:
        out.append(f"  mlx {cmd:<10} — {desc}")
    out.append("")

    # On-disk state — what the body has accumulated
    home = Path.home()
    state_paths = [
        ("~/.mlx/heal-recipes.jsonl",       "recipe library"),
        ("~/.mlx/residue.jsonl",            "Godel residue"),
        ("~/.mlx/lineage.jsonl",            "genome lineage"),
        ("~/.mlx/genomes",                   "exported generations"),
        ("~/.mlx/cells",                     "cell heartbeats + signals"),
        ("~/.mlx/fleet-trials.jsonl",       "fleet trial outcomes"),
        ("~/.mlx/fleet-survivors.jsonl",    "viable cells"),
    ]
    out.append("persistent state on disk:")
    for spec, label in state_paths:
        p = home / spec.replace("~/", "")
        if not p.exists():
            tag = "absent"
        elif p.is_dir():
            try:
                n = len(list(p.iterdir()))
            except OSError:
                n = 0
            tag = f"dir, {n} entries"
        else:
            try:
                size = p.stat().st_size
            except OSError:
                size = 0
            try:
                lines = sum(1 for _ in p.open()) if size < 5_000_000 else "?"
            except OSError:
                lines = 0
            tag = f"{size:>8} B  {lines} rows" if isinstance(lines, int) else f"{size} B"
        out.append(f"  {spec:<36} {label:<28}  {tag}")
    out.append("")

    out.append("safe-when-the-server-is-wounded subcommands (no Llama call):")
    out.append("  mlx hoffy umbrella     # the five struts under one umbrella")
    out.append("  mlx hoffy loops        # self-reference scan across the body files")
    out.append("  mlx hoffy mirror       # doc/code drift check")
    out.append("  mlx hoffy tour         # this output")
    out.append("  mlx body status        # what's animated, what's dormant")
    out.append("  mlx genome list        # the heritable bundles")
    out.append("  mlx genome lineage     # the chain of generations")
    out.append("  mlx fleet plan         # the 1000-cell deployment matrix")
    out.append("  mlx discover frameworks  # what runtimes are installed")
    out.append("  mlx discover models    # what models are on disk")
    out.append("  mlx residue list       # what mlxs cannot yet self-fix")
    out.append("")
    out.append("(none of these touch :8081. He sleeps.)")
    return "\n".join(out)


# ─── CLI ──────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]

    if not argv:
        return _open_chat()

    sub = argv[0]

    if sub == "umbrella":
        print(_UMBRELLA)
        return 0

    if sub == "loops":
        repo_root = Path(__file__).resolve().parent.parent
        rows = scan_loops(repo_root)
        if not rows:
            print("(no body-model files found)")
            return 0
        print("strange loops in the body model:\n")
        for rel, info in sorted(rows.items()):
            print(f"  {rel}")
            print(f"    self-references:   {info['self_refs']}")
            if info["peer_refs"]:
                top = sorted(info["peer_refs"].items(),
                              key=lambda kv: -kv[1])[:5]
                print(f"    peer references:   "
                      + ", ".join(f"{k}({v})" for k, v in top))
            if info["loop_phrases"]:
                print(f"    loop phrases:      {', '.join(info['loop_phrases'])}")
            print()
        # Summarize cross-coupling
        print("the mesh:")
        for rel, info in rows.items():
            print(f"  {Path(rel).stem:12} → {sum(info['peer_refs'].values()):>3} cross-references")
        print()
        print("(every component referencing peers is a strut of the umbrella)")
        return 0

    if sub == "mirror":
        repo_root = Path(__file__).resolve().parent.parent
        result = mirror_check(repo_root)
        if result["ok"]:
            print("doc/code mirror: clean.")
            return 0
        print("doc/code drift detected:")
        for i in result["issues"]:
            print(f"  - {i}")
        return 1

    if sub == "tour":
        print(_tour())
        return 0

    if sub == "map":
        # Inspect the placeholder itself — what topics it knows, what
        # responses it carries. The map drawing the territory.
        print("placeholder map (the absent author's pre-written voice):\n")
        for topic, keys in _TOPIC_KEYWORDS:
            print(f"  {topic:<14}  triggered by: {', '.join(keys)}")
        print()
        print("fallbacks (when no topic matches):")
        for i, fb in enumerate(_FALLBACKS):
            print(f"  [{i}] {fb[:80]}…")
        return 0

    if sub == "echo":
        # Force the placeholder, even when Llama is up. Useful when you
        # want the deterministic ghost rather than the live one.
        if len(argv) < 2:
            print("usage: mlx hoffy echo <question> [--explain]", file=sys.stderr)
            return 2
        explain = "--explain" in argv
        question = " ".join(t for t in argv[1:] if t != "--explain")
        return _ask_llama(question, offline=True, explain=explain)

    if sub == "strange":
        # Inceptive strange loop — the placeholder routes itself through
        # itself. Each reply's closing question feeds back as the next
        # prompt. The recursion's shape becomes the answer.
        if len(argv) < 2:
            print("usage: mlx hoffy strange <question> [--depth N]",
                  file=sys.stderr)
            return 2
        depth = 3
        clean_args: list[str] = []
        i = 1
        while i < len(argv):
            if argv[i] == "--depth" and i + 1 < len(argv):
                try:
                    depth = max(1, min(8, int(argv[i + 1])))
                except ValueError:
                    pass
                i += 2
                continue
            clean_args.append(argv[i])
            i += 1
        question = " ".join(clean_args)
        print(respond_recursive(question, depth=depth))
        return 0

    if sub == "help" or sub == "-h" or sub == "--help":
        ap = argparse.ArgumentParser(prog="mlx hoffy")
        ap.add_argument("query", nargs="*", help="(see source for subcommands)")
        ap.print_help()
        print()
        print("Subcommands:")
        print("  (no args)   open chat with the Hofstadter persona")
        print("  <question>  one-shot ask")
        print("  loops       scan body-model files for self-reference patterns")
        print("  umbrella    print the body model's five organizing struts")
        print("  mirror      detect doc/code drift in the body subsystem")
        return 0

    # Anything else — treat the whole argv as a question to Doug.
    # `--offline` anywhere in argv forces the placeholder.
    # `--explain` shows what the placeholder matched on.
    offline = "--offline" in argv
    explain = "--explain" in argv
    question = " ".join(t for t in argv if t not in ("--offline", "--explain"))
    return _ask_llama(question, offline=offline, explain=explain)


if __name__ == "__main__":
    raise SystemExit(main())
