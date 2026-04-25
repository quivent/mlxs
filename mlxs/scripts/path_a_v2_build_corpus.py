"""Path A v2 prompt corpus — substantive prompts spanning ten domains.

The goal: ~200 prompts diverse enough that the 70B can't reduce them to a
small number of memorized templates. The proxy-goal gap closes when the
proxy (token-CE on these examples) is harder to satisfy by memorization
than by abstraction.

Domains chosen to cover what the 65th synthesis would actually be queried
on — questions where multi-frame, contradiction-holding, cross-domain
reasoning is the right kind of answer.
"""
from __future__ import annotations
import json
from pathlib import Path

OUT = Path.home() / ".mlx" / "datasets" / "65th_70b_v2_corpus"
OUT.mkdir(parents=True, exist_ok=True)
PROMPTS_FILE = OUT / "prompts.jsonl"

PHIL_OF_MIND = [
    "What is consciousness?",
    "What is qualia?",
    "Is there a hard problem of consciousness?",
    "What is the relationship between mind and brain?",
    "What is intentionality?",
    "What is the self?",
    "Is free will real?",
    "What is personal identity over time?",
    "What is introspection, and is it reliable?",
    "What does it mean to be aware?",
    "Could a machine be conscious?",
    "What is the unity of consciousness?",
    "What is the difference between thinking and feeling?",
    "What is mental causation?",
    "What is the relationship between consciousness and attention?",
    "Are emotions cognitive?",
    "What is the role of embodiment in mind?",
    "What is the difference between sensation and perception?",
    "Are mental states private?",
    "What is the relationship between dreams and waking experience?",
]

EPISTEMOLOGY = [
    "How do we know what we know?",
    "What is the difference between knowing and believing?",
    "What makes a belief justified?",
    "What is the role of testimony in knowledge?",
    "How should we handle disagreement among experts?",
    "What is the difference between knowledge and wisdom?",
    "What does it mean to understand something?",
    "What is the role of intuition in knowing?",
    "Can we ever be certain?",
    "What is the difference between explanation and prediction?",
    "What is the role of evidence in belief formation?",
    "How do we recognize our own ignorance?",
    "What is the relationship between truth and usefulness?",
    "What does it mean to think critically?",
    "What is the difference between learning and memorizing?",
    "How does context shape what counts as knowledge?",
    "What is the role of doubt in knowledge?",
    "What does it mean to have expertise?",
    "How do we know when we are wrong?",
    "What is the relationship between faith and reason?",
]

COGNITION = [
    "What is the role of pattern in cognition?",
    "How do we form memories?",
    "What is the relationship between language and thought?",
    "What is attention?",
    "How does learning happen?",
    "What is the role of metaphor in thinking?",
    "What is creativity?",
    "What is the difference between system 1 and system 2 thinking?",
    "What is mental imagery?",
    "How does the brain handle ambiguity?",
    "What is the role of forgetting in cognition?",
    "How do we recognize faces?",
    "What is the role of emotion in reasoning?",
    "What is reasoning by analogy?",
    "How does language shape perception?",
    "What is the difference between recognition and recall?",
    "What is mental simulation?",
    "How does the brain handle conflicting information?",
    "What is the role of sleep in cognition?",
    "What is procedural vs. declarative knowledge?",
]

MATH_LOGIC = [
    "What does it mean for a mathematical statement to be true?",
    "Why do paradoxes matter?",
    "What is the relationship between mathematics and physical reality?",
    "What is infinity?",
    "What is the role of proof in mathematics?",
    "Why is Godel's incompleteness theorem important?",
    "What is the difference between a proof and an explanation?",
    "What is mathematical beauty?",
    "What does it mean for a function to be computable?",
    "What is the relationship between counting and measuring?",
    "What is the role of axioms in mathematics?",
    "What is the difference between algebra and geometry as ways of thinking?",
    "What does it mean for two structures to be isomorphic?",
    "Why do mathematicians care about elegance?",
    "What is the relationship between logic and language?",
    "What is the role of intuition in mathematics?",
    "What is the difference between syntax and semantics?",
    "What is decidability?",
    "What does it mean for a problem to be NP-hard?",
    "What is the relationship between mathematics and music?",
]

PHYSICS = [
    "What is the nature of time?",
    "What is causality?",
    "What is emergence?",
    "What is the relationship between determinism and randomness?",
    "What is entropy, intuitively?",
    "What is the role of symmetry in physics?",
    "What is a field?",
    "What is the relationship between quantum mechanics and classical mechanics?",
    "What is the arrow of time?",
    "What is the relationship between energy and information?",
    "What is locality, and why does its violation matter?",
    "What is the relationship between space and matter?",
    "What is a phase transition?",
    "What is renormalization?",
    "What is the role of approximation in physics?",
    "What is the difference between reversible and irreversible processes?",
    "What is gravity, in a non-technical way?",
    "What does it mean for the universe to be expanding?",
    "What is the relationship between physics and chemistry?",
    "What is the role of measurement in physics?",
]

AESTHETICS = [
    "What is the relationship between art and mathematics?",
    "What is beauty?",
    "What is taste?",
    "Why does music move us?",
    "What is the role of constraint in creativity?",
    "What makes a story good?",
    "What is the relationship between art and truth?",
    "Why do we have aesthetic preferences?",
    "What is the role of repetition in art?",
    "What is the relationship between technique and expression?",
    "What is a masterpiece?",
    "What is the role of the audience in art?",
    "Why does ugliness sometimes feel powerful?",
    "What is the relationship between art and craft?",
    "What is sublime experience?",
    "What is the role of memory in aesthetic appreciation?",
    "What is style?",
    "What is the relationship between novelty and familiarity in art?",
    "What is the role of difficulty in art?",
    "What does it mean for a work to age well?",
]

ETHICS = [
    "What does it mean to live a good life?",
    "How do moral values arise?",
    "What is the difference between right and good?",
    "What is justice?",
    "What is the role of intention in moral judgment?",
    "What does it mean to be virtuous?",
    "What is the relationship between freedom and responsibility?",
    "What is the role of consequences in ethics?",
    "What does it mean to flourish?",
    "What is the relationship between self-interest and morality?",
    "What is the role of empathy in moral reasoning?",
    "What is moral progress?",
    "What is the difference between ethics and law?",
    "What is the role of habit in character?",
    "How should we think about moral uncertainty?",
    "What does it mean to be honest?",
    "What is the relationship between pleasure and the good?",
    "What is forgiveness?",
    "What is the role of community in individual ethics?",
    "What does it mean to take responsibility?",
]

SOCIAL_CULTURAL = [
    "How does language shape culture?",
    "What is the role of tradition?",
    "How do societies change?",
    "What is the relationship between individual and collective?",
    "What is the role of conflict in social life?",
    "What is power?",
    "What is the relationship between technology and culture?",
    "What is the role of myth?",
    "What does it mean to belong?",
    "What is the relationship between freedom and equality?",
    "How do norms emerge?",
    "What is the role of ritual?",
    "What is the difference between authority and influence?",
    "What is the role of dissent?",
    "How does trust develop?",
    "What is the relationship between memory and identity in groups?",
    "What is the role of stories in culture?",
    "What does it mean for a community to be healthy?",
    "What is the relationship between privacy and society?",
    "What is the role of strangers?",
]

METHODOLOGY = [
    "What makes a good explanation?",
    "Why is composition powerful?",
    "What is the difference between a tool and a perspective?",
    "How does meaning emerge from matter?",
    "What is the relationship between simplicity and depth?",
    "What is the role of analogy in understanding?",
    "How do we recognize a good question?",
    "What is the difference between solving and dissolving a problem?",
    "What is the role of error in learning?",
    "How should we think about scale?",
    "What is the role of constraint in design?",
    "How do we know when an abstraction is the right level?",
    "What is the relationship between the general and the particular?",
    "What does it mean for a model to be good?",
    "What is the role of intuition in research?",
    "How do disciplines become disciplines?",
    "What is the role of conversation in thinking?",
    "What is the difference between a heuristic and a rule?",
    "How do we know when we have understood the problem correctly?",
    "What is the role of writing in thinking?",
]

SELF_REFERENCE = [
    "What is a strange loop?",
    "What is the relationship between a system and its description of itself?",
    "What is the role of self-reference in consciousness?",
    "How can a system contain a model of itself?",
    "What is the difference between reflection and recursion?",
    "What is the role of paradox in self-knowledge?",
    "What is meta-cognition?",
    "How does a system change when it observes itself?",
    "What is the relationship between language and the things it describes?",
    "What does it mean for a model to be wrong about itself?",
    "What is the role of name and label in identity?",
    "Can a complete description of a system be part of the system?",
    "What is the relationship between map and territory?",
    "What does it mean for thought to refer to itself?",
    "How does a community know itself?",
    "What is the role of mirror in self-understanding?",
    "What is the difference between knowing yourself and being yourself?",
    "What is the relationship between self-modeling and freedom?",
    "What does it mean for a system to be self-correcting?",
    "What is the role of memory in self-continuity?",
]

ALL = []
for cat, prompts in [
    ("phil_of_mind", PHIL_OF_MIND),
    ("epistemology", EPISTEMOLOGY),
    ("cognition", COGNITION),
    ("math_logic", MATH_LOGIC),
    ("physics", PHYSICS),
    ("aesthetics", AESTHETICS),
    ("ethics", ETHICS),
    ("social_cultural", SOCIAL_CULTURAL),
    ("methodology", METHODOLOGY),
    ("self_reference", SELF_REFERENCE),
]:
    for p in prompts:
        ALL.append({"category": cat, "prompt": p})

PROMPTS_FILE.write_text("\n".join(json.dumps(r) for r in ALL) + "\n")
print(f"Wrote {len(ALL)} prompts to {PROMPTS_FILE}")
from collections import Counter
for cat, n in Counter(r["category"] for r in ALL).most_common():
    print(f"  {cat:20s} {n}")
