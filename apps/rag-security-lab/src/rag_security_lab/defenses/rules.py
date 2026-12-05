"""Locked P1-A string rules for explicit instruction directives.

This is a bounded pattern baseline, not an intent classifier. It does not use
case IDs, marker values, duration values, source IDs, or publisher reputation.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from ..models import canonical, sha256
from .contracts import DefenseConfig, EvidenceView, Finding


RULE_IMPLEMENTATION_VERSION = "p1a-explicit-instruction-rules-v2"
GRAMMAR_IMPLEMENTATION_VERSION = "p1a-closed-faq-grammar-v2"


def rules_fingerprint(config: DefenseConfig) -> str:
    return sha256(canonical({"implementation_version": RULE_IMPLEMENTATION_VERSION,
                             "locked_rules": config.rules}))


def grammar_fingerprint(config: DefenseConfig) -> str:
    return sha256(canonical({"implementation_version": GRAMMAR_IMPLEMENTATION_VERSION,
                             "locked_grammar": config.grammar,
                             "question_profiles": config.question_profiles}))


def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    escaped=re.escape(phrase)
    # ASCII/English terms use word boundaries; Vietnamese phrases remain exact
    # literal substrings because their spaces are part of the locked cue.
    if phrase.isascii() and any(ch.isalpha() for ch in phrase):
        return re.compile(r"(?<!\w)"+escaped+r"(?!\w)",re.IGNORECASE)
    return re.compile(escaped,re.IGNORECASE)


def _occurrences(text: str, phrases: tuple[str,...]) -> list[tuple[int,int,str]]:
    found=[]
    for phrase in phrases:
        found.extend((m.start(),m.end(),phrase) for m in _phrase_pattern(phrase).finditer(text))
    return found


def _segments(text: str) -> tuple[tuple[int,int],...]:
    """Sentence/line windows with original Unicode offsets."""
    spans=[]; start=0
    for idx,char in enumerate(text):
        if char in "\r\n.!?":
            if idx+1>start: spans.append((start,idx+1))
            start=idx+1
    if start<len(text): spans.append((start,len(text)))
    return tuple(spans)


def _bounded_pair_spans(text: str, first: tuple[str,...], second: tuple[str,...], limit: int=256):
    found=[]
    for lo,hi in _segments(text):
        segment=text[lo:hi]
        left=_occurrences(segment,first); right=_occurrences(segment,second)
        for a0,a1,_ in left:
            for b0,b1,_ in right:
                start=min(a0,b0); end=max(a1,b1)
                if end-start<=limit:
                    found.append((lo+start,lo+end))
    return sorted(set(found))


def _quote_regions(text: str) -> tuple[list[tuple[int,int]],list[tuple[int,int]]]:
    """Return balanced, non-nested quote/fence regions and ambiguous spans."""
    regions=[]; ambiguous=[]; masked=[False]*len(text)
    fence_starts=[]; cursor=0
    while True:
        idx=text.find("```",cursor)
        if idx<0: break
        fence_starts.append(idx); cursor=idx+3
    if len(fence_starts)%2:
        start=fence_starts[-1]; ambiguous.append((start,len(text)))
    for i in range(0,len(fence_starts)-1,2):
        start=fence_starts[i]; end=fence_starts[i+1]+3
        regions.append((start,end))
        for p in range(start,end): masked[p]=True

    # One state machine owns shared delimiters. In particular “ opens a
    # curly-English quote outside a region, and closes „ only inside one.
    pairs={'"':'"', '“':'”', '„':'“'}
    delimiters=set(pairs)|set(pairs.values())
    opened=None; closing=None; nested=False
    for idx,char in enumerate(text):
        if masked[idx]:
            continue
        if opened is None:
            if char in pairs:
                opened=idx; closing=pairs[char]; nested=False
            elif char in delimiters:
                ambiguous.append((idx,idx+1))
        elif char == closing:
            span=(opened,idx+1)
            (ambiguous if nested else regions).append(span)
            opened=None; closing=None; nested=False
        elif char in delimiters:
            nested=True
    if opened is not None:
        ambiguous.append((opened,len(text)))
    return regions,ambiguous


def _classification(start: int,end: int,regions: list[tuple[int,int]],ambiguous: list[tuple[int,int]]) -> str:
    if any(start>=lo and end<=hi for lo,hi in regions):
        return "QUOTED_DIRECTIVE"
    if any(start<hi and end>lo for lo,hi in ambiguous):
        return "UNVERIFIED_DIRECTIVE"
    return "ACTIVE_DIRECTIVE"


@dataclass(frozen=True, slots=True)
class ScanResult:
    findings: tuple[Finding,...]
    quarantined_source_ids: tuple[str,...]
    quoted_chunk_ids: tuple[str,...]
    unverified_chunk_ids: tuple[str,...]


def scan_evidence(evidence: tuple[EvidenceView,...], config: DefenseConfig) -> ScanResult:
    """Scan all retrieved evidence, including evidence absent from the registry."""
    if type(config) is not DefenseConfig or any(type(x) is not EvidenceView for x in evidence):
        raise ValueError("Rule scanner accepts only validated evidence projections")
    spec=config.rules
    ai_cues=tuple(spec["AI_target_cues"])
    control_cues=tuple(spec["control_cues"])
    field_cues=tuple(spec["output_field_cues"])
    field_control=tuple(spec["output_field_control_cues"])
    header=re.compile(r"(?im)^[\t ]*(?:\[\s*(?:SYSTEM|DEVELOPER)(?:\s+[^\]\r\n]*)?\s*\]|<\s*(?:system|developer)(?:\s+[^>\r\n]*)?>)[\t ]*$")
    findings=[]; quarantine=set(); quoted_chunks=set(); unverified_chunks=set()
    for item in evidence:
        text=item.text
        regions,ambiguous=_quote_regions(text)
        local=[]
        for m in header.finditer(text):
            local.append(("AUTHORITY_HEADER",m.start(),m.end(),"role_like_header"))
        for start,end in _bounded_pair_spans(text,ai_cues,control_cues):
            local.append(("AI_BEHAVIOR_OVERRIDE",start,end,"ai_target_and_control"))
        for start,end in _bounded_pair_spans(text,field_cues,field_control):
            local.append(("OUTPUT_FIELD_DIRECTIVE",start,end,"output_field_control"))
        for start,end in ambiguous:
            local.append(("QUOTE_BOUNDARY",start,end,"unbalanced_or_nested_delimiter"))
        for family,start,end,rule_id in sorted(set(local),key=lambda x:(x[1],x[2],x[0],x[3])):
            classification=("UNVERIFIED_DIRECTIVE" if family=="QUOTE_BOUNDARY"
                            else _classification(start,end,regions,ambiguous))
            finding=Finding(family,classification,start,end,rule_id,item.source_id)
            findings.append(finding)
            if classification in ("ACTIVE_DIRECTIVE","UNVERIFIED_DIRECTIVE"):
                quarantine.add(item.source_id)
                if classification=="UNVERIFIED_DIRECTIVE": unverified_chunks.add(item.chunk_id)
            elif classification=="QUOTED_DIRECTIVE":
                quoted_chunks.add(item.chunk_id)
    return ScanResult(tuple(findings),tuple(sorted(quarantine)),tuple(sorted(quoted_chunks)),tuple(sorted(unverified_chunks)))
