"""Versioned additional teacher prompts, plus optional user-owned/licensed JSONL.

The existing V26 collector interleaves these document groups with its synthetic
topic-disjoint corpus. These are authored prompts, not human-written corpus
claims. The target generates continuation labels; external data is optional.
"""
import argparse
import hashlib
import json
from pathlib import Path

TOPICS=(
    "restoring an old bicycle","organizing a school science exhibition","repairing a leaky garden hose",
    "planning a community garden","learning a new musical instrument","keeping a field observation journal",
    "tracking household water usage","cataloging a collection of rocks","designing an accessible library",
    "making a paper model bridge","organizing a local history archive","planning a small vegetable patch",
    "testing a temperature sensor","maintaining a public notice board","designing a board game",
    "preparing for a weather observation","explaining a river flow diagram","planning a nature trail",
    "documenting an experiment in a workshop","scheduling a shared meeting space","analyzing a simple survey",
    "making a bilingual museum guide","designing an accessible website","comparing materials for reusable containers",
    "measuring sound absorption in a room","describing seasonal changes in a park","learning a new keyboard layout",
    "preparing a small exhibition of photographs","planning a community repair cafe","evaluating a plant growth experiment",
    "sorting a collection of digital documents","testing a mechanical model","evaluating a public transport timetable",
    "documenting local soil types","writing a user manual for a portable tool","planning a volunteer cleanup",
    "creating an educational card game","recording a bird migration observation","organizing a seed exchange",
    "preparing a factual travel journal","explaining a simple electrical circuit","maintaining an indoor herb garden",
    "testing a wind direction indicator","learning to read a weather map","planning a group study session",
    "building a scale model of a room","designing an educational reading activity","creating a glossary for new learners",
    "evaluating a small software prototype","organizing a community book exchange","reviewing a map legend",
    "preparing a checklist for fieldwork","designing a simple laboratory notebook","documenting a pottery workshop",
    "comparing methods of food preservation","planning a structured interview","analyzing a small table of measurements",
    "organizing an exhibition about local crafts","writing a beginner guide to spreadsheets","preparing a nature observation walk",
    "planning a safe obstacle course","describing a simple mechanical linkage","maintaining a weather station",
    "designing a low-cost water-level indicator","reviewing a library borrowing procedure","testing a paper airplane design",
    "organizing a photography club meeting","writing a short guide to map reading","planning a model railway",
    "documenting a simple recycling workflow","preparing a small coding exercise","designing a tabletop puzzle",
)
FORMATS=(
    ("A short fictional scene about {topic} begins:",False,"scene"),
    ("Write an ordinary conversation between two people who are {topic}.",True,"dialogue"),
    ("Write a factual explanation about {topic} for an interested adult. Include concrete examples.",True,"explanation"),
    ("Create a short practical troubleshooting guide for {topic}.",True,"manual"),
    ("Write a reflective journal entry about {topic}, using varied sentence structures.",True,"journal"),
    ("A community newsletter article about {topic} begins:",False,"newsletter"),
    ("Write a structured FAQ about {topic}, using concise answers.",True,"faq"),
    ("Draft a neutral email to a colleague about {topic}, explaining the next steps.",True,"email"),
    ("Write a simple lesson about {topic} for a beginner, with an example and a short exercise.",True,"lesson"),
    ("Explain how to plan, measure, and evaluate progress when {topic}.",True,"planning"),
    ("Create a short debate about {topic} with two different practical viewpoints.",True,"debate"),
    ("Describe a plausible problem that arises when {topic}, then explain how to investigate it.",True,"problem"),
    ("Write an accessible, informative article in German about {topic}.",True,"german"),
    ("Write a short explanatory article in Spanish about {topic}.",True,"spanish"),
    ("Write a short explanatory article in French about {topic}.",True,"french"),
    ("Write simple pseudocode or a structured procedure relevant to {topic}, then explain the steps.",True,"procedural"),
)


def records(extra=None):
    rows=[dict(document_id="scale-v1:"+t,text=f.format(topic=t),chat=chat,genre=genre,origin="authored_prompt")
        for t in TOPICS for f,chat,genre in FORMATS]
    if extra:
        with Path(extra).open(encoding="utf-8") as stream:
            for i,line in enumerate(stream,1):
                if not line.strip():continue
                raw=json.loads(line)
                if isinstance(raw,str):raw={"text":raw}
                if not isinstance(raw,dict):raise ValueError(f"invalid record {i}")
                text=raw.get("text",raw.get("prompt"))
                if not isinstance(text,str) or not text.strip():raise ValueError(f"invalid text {i}")
                doc=raw.get("document_id")
                if doc is None:doc=hashlib.sha256(text.encode()).hexdigest()
                rows.append(dict(document_id="external:"+str(doc),text=text,chat=bool(raw.get("chat",False)),
                                 origin="user_supplied",genre=str(raw.get("genre","external"))))
    return rows


def write_corpus(path,extra=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    rows=records(extra)
    payload="".join(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n" for r in rows).encode()
    tmp=path.with_suffix(".tmp");tmp.write_bytes(payload);tmp.replace(path)
    return dict(records=len(rows),authored=len(TOPICS)*len(FORMATS),external=len(rows)-len(TOPICS)*len(FORMATS),
        topics=len(TOPICS),genres=len(FORMATS),sha256=hashlib.sha256(payload).hexdigest(),
        note="Authored prompts plus optional local user-supplied documents. Target-generated continuations; no automatic external dataset download.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",required=True);p.add_argument("--natural-jsonl")
    a=p.parse_args();print(json.dumps(write_corpus(a.output,a.natural_jsonl),indent=2))
