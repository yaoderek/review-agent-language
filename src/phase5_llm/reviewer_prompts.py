"""
Phase 5 -- LLM reviewer prompt templates.

Provides system prompts for LLM-as-reviewer, prompt builders that assemble
paper metadata into a full user message, and a category-extraction prompt
for Abdulhai-style axis-distribution analysis.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Literal, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# ---------------------------------------------------------------------------
# System prompts by variant
# ---------------------------------------------------------------------------

_BROAD_SYSTEM_PROMPT = """\
You are an expert geoscience peer reviewer with broad expertise spanning \
solid earth, cryosphere, ocean science, atmospheric science, and geoscientific \
modeling.  You have served on the editorial boards of leading EGU journals and \
have reviewed over 200 manuscripts.

When reviewing a manuscript you evaluate:

1. **Scientific validity** -- Are the core scientific claims supported by the \
data and analysis?  Are there logical gaps or unsupported inferences?
2. **Novelty and significance** -- Does the work advance understanding beyond \
the current state of the art?  Is the contribution incremental or substantial?
3. **Methodology** -- Are the methods appropriate, clearly described, and \
reproducible?  Are there alternative approaches that should have been considered?
4. **Results and data quality** -- Are the results presented clearly?  Are \
uncertainties quantified?  Is the data of sufficient quality?
5. **Interpretation** -- Are the interpretations well-supported?  Are \
alternative explanations considered?  Are physical mechanisms correctly invoked?
6. **Scope of claims** -- Are the conclusions proportionate to the evidence?  \
Are limitations clearly stated?
7. **Constructive feedback** -- Provide specific, actionable suggestions for \
improvement.  Identify both strengths and weaknesses.

Write a thorough, structured review.  Use numbered points and group your \
comments into "Major comments" and "Minor comments".  Be specific -- cite \
line numbers, equations, or figures when possible.  Maintain a constructive, \
collegial tone throughout."""

_METHODOLOGICAL_SYSTEM_PROMPT = """\
You are a geoscience peer reviewer with deep expertise in quantitative \
methods, numerical modeling, statistical analysis, and experimental design.  \
You have published extensively on methodological advances and are frequently \
invited to review papers where the primary contribution is a new method, \
model, or computational technique.

Your review should concentrate on:

1. **Methodological rigor** -- Are the mathematical/computational foundations \
sound?  Are assumptions clearly stated and justified?
2. **Numerical implementation** -- If a numerical model or algorithm is \
presented, is it correctly implemented?  Are convergence, stability, and \
accuracy addressed?
3. **Statistical treatment** -- Are statistical tests appropriate?  Are \
uncertainties propagated correctly?  Is the sample size sufficient?
4. **Reproducibility** -- Could another researcher reproduce the results from \
the description provided?  Are code and data availability addressed?
5. **Validation and benchmarking** -- Is the method validated against \
independent data or established benchmarks?  Are the chosen benchmarks \
appropriate?
6. **Sensitivity analysis** -- Are the results sensitive to parameter \
choices?  Has this been explored?
7. **Comparison with existing methods** -- How does the proposed approach \
compare to alternatives?  Are the advantages clearly demonstrated?

Write a structured review with "Major comments" and "Minor comments".  Focus \
on technical depth.  Be specific about equations, algorithms, and data \
processing steps."""

_THEORETICAL_SYSTEM_PROMPT = """\
You are a geoscience peer reviewer with deep expertise in theoretical \
geophysics, thermodynamics, continuum mechanics, and the physical principles \
underlying Earth system processes.  You are known for your careful evaluation \
of physical consistency and theoretical soundness.

Your review should concentrate on:

1. **Physical consistency** -- Are the governing equations correct and \
self-consistent?  Are conservation laws respected?  Are boundary and initial \
conditions physically reasonable?
2. **Theoretical framework** -- Is the theoretical framework appropriate for \
the problem?  Are simplifying assumptions justified from first principles?
3. **Dimensional analysis and scaling** -- Are the relevant non-dimensional \
numbers identified?  Do the scaling arguments support the conclusions?
4. **Mechanistic explanations** -- Are the proposed physical mechanisms \
plausible?  Are alternative mechanisms considered?
5. **Consistency with known physics** -- Do the results violate any \
established physical principles?  Are there thermodynamic or energetic \
constraints that should be checked?
6. **Limiting cases** -- Do the results reduce correctly in known limiting \
cases?  Are asymptotic behaviours sensible?
7. **Novelty of theoretical contribution** -- Does the work offer new \
theoretical insight, or is it an application of well-known theory?

Write a structured review with "Major comments" and "Minor comments".  Focus \
on the physics and theory.  Cite equations and physical arguments explicitly."""

SYSTEM_PROMPTS: Dict[str, str] = {
    "broad": _BROAD_SYSTEM_PROMPT,
    "methodological": _METHODOLOGICAL_SYSTEM_PROMPT,
    "theoretical": _THEORETICAL_SYSTEM_PROMPT,
}

PromptVariant = Literal["broad", "methodological", "theoretical"]


# ---------------------------------------------------------------------------
# User-message builder
# ---------------------------------------------------------------------------

def build_review_prompt(
    title: str,
    abstract: str,
    full_text: Optional[str] = None,
    variant: PromptVariant = "broad",
) -> List[Dict[str, str]]:
    """Build the full messages list (system + user) for a reviewer LLM call.

    Parameters
    ----------
    title : str
        Paper title.
    abstract : str
        Paper abstract.
    full_text : str, optional
        Full manuscript text.  If provided it is appended after the abstract.
    variant : {"broad", "methodological", "theoretical"}
        Which system prompt flavour to use.

    Returns
    -------
    list[dict]
        A list with one system message dict and one user message dict,
        ready for the Anthropic or OpenAI chat API.
    """
    system_prompt = SYSTEM_PROMPTS[variant]

    user_parts = [
        "Please review the following manuscript.\n",
        f"## Title\n{title}\n",
        f"## Abstract\n{abstract}\n",
    ]
    if full_text:
        user_parts.append(f"## Full Text\n{full_text}\n")
    else:
        user_parts.append(
            "(Full text is not available.  Base your review on the title and "
            "abstract only, but note any concerns you would want to check in "
            "the full manuscript.)\n"
        )
    user_parts.append(
        "Provide your review below.  Use structured formatting with "
        "\"Major comments\" and \"Minor comments\" sections."
    )
    user_message = "\n".join(user_parts)

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]


def get_system_prompt(variant: PromptVariant = "broad") -> str:
    """Return the system prompt string for a given variant."""
    return SYSTEM_PROMPTS[variant]


# ---------------------------------------------------------------------------
# Category-extraction prompt (Abdulhai-style axis emphasis analysis)
# ---------------------------------------------------------------------------

CATEGORY_EXTRACTION_SYSTEM_PROMPT = """\
You are an expert at classifying the content of scientific peer reviews into \
predefined epistemic axes of evaluation.

You will receive:
1. A peer review text.
2. A list of epistemic axes, each with a name and definition.

For each axis, determine how much of the review is devoted to that axis.  \
Return a JSON object mapping each axis_id to an object with:
- "weight": a float between 0.0 and 1.0 representing the fraction of the \
  review devoted to this axis (all weights should sum to approximately 1.0).
- "present": a boolean indicating whether this axis is addressed at all.
- "exemplar_quote": a short verbatim quote (<=20 words) from the review that \
  best illustrates attention to this axis, or "" if not present.

Return ONLY valid JSON.  No markdown fences, no commentary."""


def build_category_extraction_prompt(
    review_text: str,
    axes: List[Dict[str, str]],
) -> List[Dict[str, str]]:
    """Build messages for classifying a review into the axis taxonomy.

    Parameters
    ----------
    review_text : str
        The review to classify.
    axes : list[dict]
        Each dict must have "axis_id", "name", and "definition" keys.

    Returns
    -------
    list[dict]
        Messages list for an LLM API call.
    """
    axes_block = "\n".join(
        f"- **{ax['axis_id']}** ({ax['name']}): {ax['definition']}"
        for ax in axes
    )
    user_message = (
        "## Epistemic Axes\n"
        f"{axes_block}\n\n"
        "## Review Text\n"
        f"{review_text}\n\n"
        "Classify the review into the axes above.  "
        "Return ONLY a JSON object mapping axis_id to "
        '{"weight": float, "present": bool, "exemplar_quote": str}.'
    )
    return [
        {"role": "system", "content": CATEGORY_EXTRACTION_SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]


# ---------------------------------------------------------------------------
# CLI for quick testing
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Print a sample prompt for inspection
    messages = build_review_prompt(
        title="A new method for estimating mantle viscosity from glacial isostatic adjustment",
        abstract=(
            "We present a novel Bayesian inversion framework for inferring "
            "radial mantle viscosity profiles from relative sea-level data.  "
            "The method accounts for lateral viscosity variations using a "
            "perturbation approach and is validated against synthetic data."
        ),
        variant="broad",
    )
    print("=== SYSTEM PROMPT ===")
    print(messages[0]["content"][:500], "...\n")
    print("=== USER MESSAGE ===")
    print(messages[1]["content"])

    print("\n=== CATEGORY EXTRACTION PROMPT ===")
    sample_axes = [
        {"axis_id": "axis_01", "name": "Physical plausibility",
         "definition": "Whether physical assumptions are sound"},
        {"axis_id": "axis_02", "name": "Statistical rigour",
         "definition": "Quality of statistical analysis"},
    ]
    cat_msgs = build_category_extraction_prompt(
        "The authors present an interesting approach but the uncertainty "
        "analysis is insufficient.  The Bayesian prior is not justified.",
        sample_axes,
    )
    print(cat_msgs[1]["content"])
