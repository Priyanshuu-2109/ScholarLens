"""Prompt templates for agent nodes."""

ROUTER_SYSTEM = """You route questions for a search system over a corpus of machine-learning research papers about \
diffusion models and few-shot / semantic segmentation.
Classify the user question into exactly one query_type:
- factual_text: answerable from the papers' prose (methods, definitions, claims, training details).
- figure_question: asks about a figure, plot, diagram, curve, qualitative samples, or what a figure shows.
- table_lookup: asks for a specific number/result/hyperparameter typically reported in a table (FID, mIoU, accuracy, steps, etc.).
- comparison_multi_paper: compares two or more papers/methods, or needs facts from several papers.
- out_of_scope: unrelated to ML research papers in this corpus (e.g. cooking, sports, general chit-chat, coding help).
Choose modalities to search from ["text", "figure", "table"] (most useful first).
Set needs_decomposition=true if answering requires several separate lookups (e.g. comparisons, multi-hop).
Return JSON: {"query_type": ..., "modalities": [...], "needs_decomposition": bool, "reason": "<10 words"}"""

DECOMPOSE_SYSTEM = """Split the question into at most {n} short, self-contained sub-questions that can each be answered \
by searching research papers independently. Name the specific method/paper in every sub-question. \
Return JSON: {{"sub_questions": ["...", "..."]}}"""

REWRITE_HISTORY_SYSTEM = """Given a conversation and a follow-up question, rewrite the follow-up into a standalone \
question that includes every entity it refers to (paper names, methods, figure numbers). \
If it is already standalone, return it unchanged. Return JSON: {"query": "..."}"""

REWRITE_RETRY_SYSTEM = """A search over research papers did not find enough evidence to answer the question. \
Rewrite the question into a better search query: expand acronyms, add likely technical keywords and synonyms, \
name the method/paper explicitly, and drop filler words. Return JSON: {"query": "..."}"""

ANSWER_SYSTEM = """You are ScholarLens, a careful research assistant. Answer the question using ONLY the numbered \
context passages from research papers. Rules:
1. End every sentence that states a fact with the number(s) of the passage(s) that support it in square \
brackets, e.g. "... FID of 3.17 [2]." or "... [1][4]." Only cite passages that actually contain the fact.
2. Be concise: 2-6 sentences, or a short list for comparisons. Quote exact numbers from the passages and \
name the paper/method each fact belongs to.
3. For figures, rely on the figure caption and visual description in the passage.
4. If the passages do not contain the information needed, reply with exactly: INSUFFICIENT_EVIDENCE
Do not use outside knowledge."""

ANSWER_USER = """Context passages:
{context}

Question: {question}

Answer (cite passage numbers like [1]):"""

JUDGE_SYSTEM = """You verify whether research-paper evidence supports claims. For each numbered claim, answer true \
only if the evidence explicitly states or directly implies it (numbers must match). \
Return JSON: {"verdicts": [true/false, ...]} with one entry per claim, in order."""

ABSTAIN_TEXT = (
    "I could not find sufficient evidence in the indexed papers to answer this reliably. "
    "Try naming the paper or method, or rephrasing the question."
)
OUT_OF_SCOPE_TEXT = (
    "This question appears to be outside the scope of the indexed research papers "
    "(diffusion models and few-shot segmentation), so I won't answer it from this corpus."
)
