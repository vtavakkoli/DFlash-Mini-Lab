"""Topic-disjoint larger synthetic natural-language corpus, optional local JSONL.

Local documents are user-provided; no automatic download or licensing assumption.
Group by document ID, exclude duplicate exact text and held-out prompts.
"""
import hashlib
import json
import random
from pathlib import Path
from experiments.qwen.qwen_v25_corpus import TOPICS,TEMPLATES

EXTRA_TOPICS=("avian anatomy","automated inventory","landscape painting","seismic sensors","bread baking",
    "urban cycling","classroom assessment","artificial wetlands","planetary rings","railway engineering",
    "building acoustics","paper manufacturing","thermal cameras","astronomical clocks","farmer cooperatives",
    "library classification","shipbuilding","geothermal heating","language translation","dental materials",
    "urban parks","ceramic firing","textual analysis","nonlinear dynamics","public statistics","seed preservation",
    "mechanical watches","document indexing","civil engineering","cloud formation","ocean waves","forest soils",
    "collective decision making","aquarium maintenance","historical maps","animal communication","agricultural machinery",
    "surface tension","water purification","scientific notation","camera exposure","land management",
    "mechanical gears","embedded controllers","rain gauges","scientific writing","numerical simulation",
    "protein folding","time-series analysis","software debugging","ecosystem restoration","geological strata",
    "art conservation","solar water heating","road maintenance","distributed sensors","human factors",
    "architectural acoustics","spectral analysis","probability models","workshop safety","library digitization",
    "plant breeding","optical microscopy","village markets","river sediments","cooperative games","statistical inference")
EXTRA_TEMPLATES=(
    ("A short story about a researcher learning {} begins as follows:",False),
    ("Write a natural dialogue explaining {} through everyday examples.",True),
    ("Draft a troubleshooting note about {} in plain language.",True),
    ("What would a student misunderstanding {} say, and how should a teacher respond?",True),
    ("Write a coherent news-style explanatory feature about {} without inventing current events.",True),
    ("A practical problem involving {} can be solved by",False),
    ("Write a small set of reasoning questions about {} with step-by-step answers.",True),
    ("Create an informal letter explaining a project about {}.",True),
)
CONFIRM_TOPICS=("lichen symbiosis","clock escapements","mangrove zonation","manuscript illumination",
                "aquifer recharge","stained glass restoration","non-Euclidean tilings","estuarine sedimentation",
                "paper marbling","acoustic impedance matching")
CONFIRM_TEMPLATES=("Explain {} in ordinary language with an example.","Write a concise but detailed lesson on {}.",
    "Describe the main principles and one limitation of {}.","Discuss practical applications of {}.",
    "Write an explanatory article about {} for a motivated beginner.")


def confirmation_cases():
    return [("confirmation",t.format(x),None) for x in CONFIRM_TOPICS for t in CONFIRM_TEMPLATES]


def normalized(s):return " ".join(s.casefold().split())


def splits(seed,corpus_file=None):
    rng=random.Random(seed)
    topics=list(dict.fromkeys(TOPICS+EXTRA_TOPICS));rng.shuffle(topics)
    n=len(topics);i=int(.7*n);j=int(.85*n)
    out={}
    for name,group in (("train",topics[:i]),("calibration",topics[i:j]),("validation",topics[j:])):
        out[name]=[(t.format(topic),chat) for topic in group for t,chat in TEMPLATES+EXTRA_TEMPLATES]
        rng.shuffle(out[name])
    if corpus_file:
        # Keep documents (not windows) disjoint. Duplicate texts are assigned
        # only once even if they have different document IDs.
        from experiments.qwen.qwen_v25_corpus import confirmation_cases as old_confirmation
        from experiments.qwen.run_qwen_v16 import cases
        from experiments.qwen.run_qwen_v17 import suite
        from experiments.qwen.run_qwen_v15 import PROMPTS
        from experiments.qwen.qwen_v26_scale_oracle import oracle_cases
        held={normalized(q) for _,q,_ in confirmation_cases()+old_confirmation()+cases()+suite("generation")+suite("long")+oracle_cases()}
        held.update(normalized(q) for q in PROMPTS)
        seen={normalized(q) for rows in out.values() for q,_ in rows}
        natural={k:[] for k in out};groups={}
        with Path(corpus_file).open(encoding="utf-8") as stream:
            for no,line in enumerate(stream,1):
                if not line.strip():continue
                row=json.loads(line)
                if isinstance(row,str):text=row;group=None;chat=False
                elif isinstance(row,dict):
                    text=row.get("text",row.get("prompt"));group=row.get("document_id");chat=bool(row.get("chat",False))
                else:raise ValueError(f"invalid JSONL record {no}")
                if not isinstance(text,str) or not text.strip():raise ValueError(f"empty document at {no}")
                full_norm=normalized(text)
                if full_norm in held or any(x in full_norm for x in held if len(x)>16):continue
                # Deduplicate the actual bounded input, not only the full document.
                text=text[:4000]
                norm=normalized(text)
                if norm in seen:continue
                seen.add(norm)
                group=str(group) if group is not None else hashlib.sha256(norm.encode()).hexdigest()
                digest=int(hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()[:12],16)%100
                name="train" if digest<70 else "calibration" if digest<85 else "validation"
                groups[group]=name;natural[name].append((text,chat))
        if not all(natural.values()):raise ValueError("local corpus must have nonempty document-disjoint splits")
        # Interleave rather than append so finite token budgets actually use natural text.
        for name in out:
            rng.shuffle(natural[name]);synthetic=out[name];local=natural[name]
            inter=[]
            for k in range(max(len(synthetic),len(local))):
                if k<len(local):inter.append(local[k])
                if k<len(synthetic):inter.append(synthetic[k])
            out[name]=inter
    return out


def manifest(seed,corpus_file=None):
    data=splits(seed,corpus_file)
    return dict(schema="v26-corpus-1",seed=seed,prompt_counts={k:len(v) for k,v in data.items()},
        sha256=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest(),
        local_corpus_sha256=hashlib.sha256(Path(corpus_file).read_bytes()).hexdigest() if corpus_file else None,
        confirmation_sha256=hashlib.sha256(json.dumps(confirmation_cases()).encode()).hexdigest(),
        note="Synthetic natural-language prompts plus optional local document-disjoint continuations; external semantic overlap not guaranteed absent.")
