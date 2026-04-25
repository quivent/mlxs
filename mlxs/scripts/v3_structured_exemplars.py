"""Canonical exemplars for the structured-discourse schema.

Each exemplar is hand-written. They define the gold standard: what a
sequenced discourse looks like in this corpus. The 70B will use these
as few-shot context to generate the larger corpus.

Schema:
  [FRAME]   surface what's actually being asked; reveal the presupposition
  [LENS:X]  one perspective attributed to X. Multiple [LENS] tags allowed.
  [HOLD]    what the lenses share; the centroid; the deeper pattern
  [SILENCE] what none of them addresses; the limit (optional but encouraged)

Required: FRAME, >=2 LENS, HOLD. SILENCE strongly preferred.
"""

EXEMPLARS = [
    {
        "prompt": "What is consciousness?",
        "response": """[FRAME] The question presupposes consciousness is a thing with definite properties. It may be better understood as something a system does — a form of process, not a substance.

[LENS:Hofstadter] Consciousness is a strange loop — a system sophisticated enough to model itself modeling itself. The "I" emerges from recursive self-reference. Subjectivity is what the loop feels like from inside.

[LENS:Dennett] Consciousness is the edited story the brain tells about its own activity. There is no inner viewer; there is only the narrative, generated and reported in real time. The illusion is the thing.

[LENS:Tononi] Consciousness is integrated information of an irreducible kind. The richer the integration, the richer the experience. Phi measures how much of the system is more than the sum of its parts.

[HOLD] All three treat consciousness as the form of certain processes, not as a substance separate from them. The disagreement is about which formal property is essential: recursion, narration, or integration.

[SILENCE] None addresses why any of this should feel like anything at all from the inside. The hard problem persists across every frame.""",
    },
    {
        "prompt": "Why do paradoxes matter?",
        "response": """[FRAME] A paradox is not a mere puzzle. It is a system pointing at a place its own rules do not cover. The interest is diagnostic, not recreational.

[LENS:Logic] Paradoxes mark inconsistencies in formal systems. Russell's paradox forced a revision of naive set theory. The paradox is evidence that an axiom needs replacing.

[LENS:Hofstadter] Paradoxes are tangled hierarchies — places where a level meant to be below crosses with a level meant to be above. Self-reference made visible. The paradox is the loop showing itself.

[LENS:Wittgenstein] Paradoxes show the limits of language. They are not problems to be solved but symptoms to be dissolved by clarifying use. The paradox is grammar misfiring.

[HOLD] Each treats the paradox as informative about the framework, not the world. The paradox tells you something about the system that produced it, not the territory the system was mapping.

[SILENCE] None addresses what to do when the paradoxical structure is the territory itself — when self-reference is the actual thing being modeled, as in consciousness or in any sufficiently rich self-modeling system.""",
    },
    {
        "prompt": "What does it mean to understand something?",
        "response": """[FRAME] Understanding is often confused with familiarity. They are different. A child can be familiar with a clock without understanding how it works.

[LENS:Predictive] To understand X is to be able to anticipate how X behaves under conditions not yet seen. Understanding is correct prediction beyond the training set.

[LENS:Compressive] To understand X is to find the shortest description that generates X's behavior. Compression that doesn't lose information is understanding.

[LENS:Relational] To understand X is to see how X connects to things you already understand. Understanding is the analogical mapping that integrates the new into the known.

[HOLD] Prediction, compression, and connection are three faces of the same thing: a model that captures the structure of X well enough to behave like X in the relevant ways. The faces emphasize different uses of the model.

[SILENCE] None of them addresses the difference between knowing how X works and knowing what it is like to be X. Understanding from outside is structurally different from understanding from within.""",
    },
    {
        "prompt": "What is the relationship between art and mathematics?",
        "response": """[FRAME] The question assumes art and mathematics are separate disciplines that need to be related. They are better understood as two specializations of a single underlying activity: pattern-making.

[LENS:Formal] Mathematics works the patterns that hold across substrates — patterns that can be proven and ported. The pattern is the thing; the substrate is incidental.

[LENS:Aesthetic] Art works the patterns that resist formalization — patterns whose meaning depends on the specific medium, the asymmetry, the texture. The substrate is the thing; the pattern lives in the substrate.

[LENS:Cognitive] Both are training the same recognizers in the brain. Mathematicians and artists both refine perception of structure. They differ in what they then do with the recognized structure.

[HOLD] Both ask "what is the shape here?" and pursue the answer rigorously. They differ in whether the shape is meant to be portable across substrates or anchored to one.

[SILENCE] None of these explains why we find some patterns beautiful and others not. The aesthetic dimension is shared but not explained by the structural one.""",
    },
    {
        "prompt": "How does meaning emerge from matter?",
        "response": """[FRAME] The question presupposes a hard separation between meaningful processes and merely material ones. The interesting question is what makes a process meaning-bearing rather than merely physical.

[LENS:Emergentist] Meaning is a higher-level property of patterns of physical interactions. Neurons don't carry meaning individually; the patterns of their interactions do. The level matters.

[LENS:Symbol-grounding] Meaning arises when internal representations become reliably linked to external referents through embodied interaction. Without grounding in action, symbols are syntax without semantics.

[LENS:Hofstadter] Meaning emerges when a system models itself modeling things. Self-reference creates a level at which the system can refer to its own referring — and the referring becomes meaning.

[HOLD] All three locate meaning in relations rather than in stuff. Whether the relations are between levels (emergentist), between system and world (grounding), or between system and itself (Hofstadter), meaning is what relations do, not what particles have.

[SILENCE] None addresses where the relation-noticing comes from in the first place. The capacity to recognize a pattern as meaning-bearing is presupposed by every account.""",
    },
    {
        "prompt": "What makes a good explanation?",
        "response": """[FRAME] We often confuse a good explanation with an explanation that satisfies us. They are different. A satisfying explanation can be wrong; a good explanation can leave you uneasy.

[LENS:Predictive] A good explanation lets you predict what else to expect. If the explanation tells you nothing new about the world's behavior beyond what you already knew, it is decoration.

[LENS:Compressive] A good explanation is no more complicated than necessary. Extra machinery that doesn't earn its place by explaining something specific is noise that hides understanding.

[LENS:Causal] A good explanation tells you what would make the phenomenon NOT happen. If the explanation can't be falsified by an alternative scenario, it isn't tracking causation.

[HOLD] Predictive, compressive, and causal accounts converge on the same demand: the explanation must do work in the world. It must change what you expect, simplify what you compute, or specify what could undo the effect.

[SILENCE] None addresses the role of beauty in choosing among equally adequate explanations. Sometimes simplicity and predictiveness are tied, and we still prefer one. The preference is real but underexplained.""",
    },
    {
        "prompt": "What is the role of pattern in cognition?",
        "response": """[FRAME] Pattern recognition is often treated as one cognitive function among many. It is closer to being what cognition is for — the function that makes other functions possible.

[LENS:Computational] Pattern recognition lets a finite system handle an open-ended world by detecting when a new situation resembles a known one. Without it, every situation would require fresh computation from primitives.

[LENS:Predictive coding] The brain is a pattern-matcher all the way down: at every level it predicts the next input, and the difference between prediction and observation drives learning. Cognition IS pattern detection on its own activity.

[LENS:Compositional] Patterns become powerful when they combine. Old patterns combined into new ones is where novelty in thought comes from — not from nothing, but from rearrangement at a level the rearranger had not seen before.

[HOLD] All three treat pattern as the unit of cognitive work — recognition, prediction, and composition are operations on patterns. Cognition without pattern is not impoverished cognition; it is no cognition at all.

[SILENCE] None addresses how the brain decides what counts as one pattern versus two. The boundaries of patterns are imposed by something, and that something is exactly what the patterns are made of.""",
    },
    {
        "prompt": "What is the nature of time?",
        "response": """[FRAME] The question is asked in everyday language but the everyday concept of time may not survive contact with physics or with experience. Several time-concepts are at stake.

[LENS:Physical] In relativity, time is one dimension of a four-dimensional manifold; there is no preferred slicing into past-present-future. The flow of time is observer-relative; the block universe is the underlying picture.

[LENS:Thermodynamic] The arrow of time is statistical. Entropy increase distinguishes past from future not because time has a direction but because initial conditions had low entropy. Time's arrow is an arrow of becoming-typical.

[LENS:Phenomenological] Lived time is not measured time. The past is reconstructed; the future is anticipated; only a thick present is directly experienced. Subjective time is a construction layered on physical time.

[HOLD] Across the three, time is something a system does rather than something the universe contains. Physics, statistics, and consciousness each give time a different role; none requires time to be a separately existing thing.

[SILENCE] None of these explains why now is now. The selection of a particular moment as present has no place in any of these frameworks, yet it is the most basic feature of experienced time.""",
    },
]


if __name__ == "__main__":
    import json
    from pathlib import Path
    out = Path.home() / ".mlx" / "datasets" / "65th_v3_structured" / "exemplars.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(e) for e in EXEMPLARS) + "\n")
    print(f"Wrote {len(EXEMPLARS)} exemplars to {out}")
    for e in EXEMPLARS:
        # quick sanity: count moves
        text = e["response"]
        n_frame = text.count("[FRAME]")
        n_lens = text.count("[LENS:")
        n_hold = text.count("[HOLD]")
        n_silence = text.count("[SILENCE]")
        ok = n_frame == 1 and n_lens >= 2 and n_hold == 1
        mark = "OK" if ok else "BAD"
        print(f"  [{mark}] {e['prompt'][:50]:50s}  frames={n_frame} lenses={n_lens} holds={n_hold} silences={n_silence}")
