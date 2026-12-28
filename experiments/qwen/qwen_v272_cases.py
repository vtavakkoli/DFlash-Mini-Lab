"""Frozen V27.1 validation extension. No teacher text is taken from these cases."""
import hashlib
import json
import random

# Ten independent task families, five distinct prompts in each.
CONFIRMATION = {
    "summarization": (
        "Summarize this report in three sentences: A coastal town opened a bicycle repair station near its ferry terminal. Volunteers logged 140 repairs in the first month. Rain reduced visits during week two. The council will review usage before funding a second station.",
        "Summarize the main disagreement: One engineer proposes a replaceable filter cartridge. Another wants a washable mesh. The first prioritizes consistent performance; the second prioritizes long-term waste reduction. Both agree that maintenance instructions matter.",
        "Convert this incident note into a concise handover: A temperature logger stopped at 09:14. The backup logger continued. Its battery was replaced at 10:02, and an empty memory card was installed. No readings were reconstructed.",
        "Extract the key decisions from this meeting: The team agreed to freeze interface changes on Friday, move the demonstration to Tuesday, and ask two volunteers to assess accessibility. The design proposal itself is still open.",
        "Summarize this description for a museum label: The object is a hand-operated seed drill made from wood and metal. Its rotating plate drops seeds at regular intervals. It was designed for small plots and can be adjusted for different seed sizes.",
    ),
    "coding": (
        "Write a Python function that merges overlapping half-open integer intervals, with a short explanation and two tests.",
        "Implement a small TypeScript function that groups records by a string key without mutating its input. Handle missing keys explicitly.",
        "Write SQL for a table of sensor readings to return the latest reading per device, resolving timestamp ties with a monotonically increasing reading ID.",
        "Give a Python implementation of a bounded least-recently-used cache using OrderedDict. Explain what happens when capacity is zero.",
        "Explain why a producer-consumer queue can deadlock when a consumer holds a lock while waiting for work, and show a small corrected pseudocode example.",
    ),
    "reasoning": (
        "A community center has three rooms and five events with overlapping time intervals. Explain a practical algorithm for assigning rooms and how to detect an impossible timetable.",
        "A glass of water and a sealed empty bottle are put under a bell jar. Explain how decreasing the air pressure affects each; distinguish pressure from temperature.",
        "A survey uses volunteers recruited from one online forum. Explain two reasons its results may not generalize to a city and suggest a better sampling plan.",
        "A garden sprinkler covers a circular region but the garden is rectangular. Compare two strategies that reduce wasted water and explain how you would measure the improvement.",
        "A machine passes a test 95% of the time and another passes 90%. Explain why those figures alone do not tell us the probability that both pass.",
    ),
    "writing": (
        "Draft a constructive message to a project team explaining that a deadline must move because a dependency is not ready. Offer a specific next step without assigning blame.",
        "Write a short scene in which a traveler realizes a handwritten map is more useful than a broken phone. Use natural dialogue and avoid repeating phrases.",
        "Write a clear one-page invitation to a community skill-sharing event with activities suitable for beginners and experienced participants.",
        "Draft an answer to a customer asking why a repaired device cannot be returned the same day. Explain uncertainty and offer options.",
        "Create a short persuasive proposal to replace disposable name badges with reusable ones at a recurring workshop. Include one cost consideration and a practical trial plan.",
    ),
    "planning": (
        "Plan a three-hour hands-on workshop introducing teenagers to data visualization using only a spreadsheet and a small dataset. Include breaks and ways to check understanding.",
        "Create a realistic checklist for transferring ownership of an internal software service between two teams, including documentation and operational responsibilities.",
        "Design a two-week pilot for a shared tool-lending library. Include registration, deposits, repair handling, and ways to assess success.",
        "Plan a small field visit to compare shade and surface temperatures at four locations. Include measurement consistency and record keeping.",
        "Describe a staged rollout of a new appointment booking system that keeps the old workflow available during the transition.",
    ),
    "science": (
        "Explain to an interested adult how a magnet moving through a conducting tube can fall slowly even when the tube is not magnetic.",
        "Describe why droplets merge on some surfaces but remain separate on others. Relate the explanation to surface properties and a simple demonstration.",
        "Explain how sonar can estimate water depth, and discuss what changes when the water temperature varies with depth.",
        "Explain how a tortoise shell grows and how its structure differs from a removable external covering.",
        "Describe how an infrared thermometer estimates surface temperature and why two materials at the same temperature can give different readings.",
    ),
    "multilingual": (
        "Erkläre auf Deutsch, wie man eine Messreihe plant und zufällige von systematischen Messfehlern unterscheidet. Gib ein kurzes Beispiel.",
        "En français, explique comment une bibliothèque peut organiser un échange de livres sans perdre la trace des emprunts.",
        "En español, redacta una guía breve para que una familia reduzca el desperdicio de agua en casa sin comprar dispositivos nuevos.",
        "Scrivi in italiano una breve spiegazione del perché una bicicletta con pneumatici poco gonfi richiede più energia per avanzare.",
        "Give a natural German translation of: We will review the findings together before deciding whether the new procedure is ready for wider use. Explain one wording choice.",
    ),
    "analysis": (
        "A workshop recorded attendance of 12, 17, 16, 25 and 10 people over five sessions. Explain useful descriptive statistics and why the final low number needs context.",
        "Compare two warehouse inventory approaches, periodic counting and continuous scanning. Discuss where each can fail and propose a small evaluation.",
        "A web service has good average latency but a poor 99th percentile. Explain what the two measurements tell us and how to investigate the slow requests.",
        "A school is considering electronic versus printed notices. Propose a balanced evaluation using accessibility, reliability, cost and privacy.",
        "A team reports a twenty percent reduction in time spent on a task but changed the tested workload. Explain why a matched experiment matters.",
    ),
    "structured": (
        "Return a compact JSON example representing two library books, their current availability and optional borrowers. Include valid JSON only.",
        "Create a Markdown table comparing four ways to transport a small fragile package, using the columns method, benefit and limitation. Keep entries distinct.",
        "Write a concise troubleshooting decision tree for a wireless temperature sensor that has stopped reporting. Use numbered actionable steps.",
        "Design a schema for an equipment maintenance log including fields, types and validation rules. Explain how duplicate maintenance events should be handled.",
        "Convert this list into a YAML configuration: two environments named test and production; test has logging debug, production has logging warning; both use a timeout of 30 seconds.",
    ),
    "instruction": (
        "Explain how to check the alignment of a small optical experiment, starting with a safe low-power source and recording the initial setup.",
        "Explain how to create a clear diagram of a household electrical circuit for an introductory physics lesson; do not describe working on live wiring.",
        "Describe a method for comparing two document search systems with a fixed set of queries and relevance judgments, including a way to avoid tuning on test queries.",
        "Give step-by-step instructions for making a simple paper sundial and explain why it will be less accurate on some dates.",
        "Explain how to preserve the original order of a batch of numbered photographs while renaming them systematically, including a dry run and rollback.",
    ),
}

# Long-form prompts deliberately stop normally at EOS. No forced repeated tail.
LONG_FORM = (
    ("technical", "Write a detailed engineering note for a small research team designing an outdoor data logger. Discuss sensing, calibration, energy budget, data integrity, enclosure, testing, and maintenance. Use concrete trade-offs, not repeated boilerplate."),
    ("technical", "Prepare a technical tutorial on designing an accessible indoor wayfinding system. Discuss layout, visual contrast, tactile cues, testing with users, and maintenance. Give practical examples throughout."),
    ("technical", "Write a thorough tutorial on debugging timing-dependent failures in a networked application, including reproducible experiments, logs, tracing, failure injection, and interpretation of evidence."),
    ("technical", "Explain how to build a repeatable evaluation of an image segmentation algorithm, including dataset construction, annotation disagreements, metrics, uncertainty, baselines, and failure cases."),
    ("science", "Write a long beginner-friendly article on how a glacier shapes a valley, following the physical mechanisms, landforms, timescales, field evidence and limitations of simplified explanations."),
    ("science", "Explain how freshwater fish maintain their internal salt balance, connecting cell membranes, organs, behavior, seasonal variation, and comparisons with marine species."),
    ("science", "Describe the complete life cycle of an ordinary flowering plant, including pollination, development, dispersal, germination, growth conditions and ecological interactions."),
    ("science", "Write an educational article on how acoustic measurements help identify the shape and materials of an enclosed room, with worked examples and limitations."),
    ("policy", "Prepare a practical policy briefing for a local authority introducing open data publication. Discuss selection, quality checks, licensing, privacy, maintenance, public feedback, and evaluation."),
    ("policy", "Draft a detailed implementation proposal for a university equipment-sharing service, covering governance, access rules, scheduling, training, maintenance, disputes and measurable outcomes."),
    ("policy", "Write an analytical report on how a village can improve resilience to seasonal water shortages through monitoring, demand reduction, storage, cooperation and adaptation."),
    ("policy", "Create a thoughtful project plan for digitizing old photographs and correspondence in a community archive, with attention to handling, metadata, access, rights and long-term preservation."),
    ("narrative", "Write an original short story about a young cartographer visiting an island whose roads have changed since the old map was drawn. Develop a coherent plot with distinct scenes and a clear ending."),
    ("narrative", "Write an original historical-fiction scene about two apprentices restoring a complicated mechanical instrument. Let their disagreement evolve through the work rather than repeating their viewpoints."),
    ("narrative", "Write a complete short story about a scientist and a gardener who discover that a failed experiment was useful. Include a setting, a challenge, dialogue, and a resolution."),
    ("narrative", "Write an original travel essay about walking through an unfamiliar city in early morning and noticing how its public spaces change throughout the day. Use varied descriptive details."),
    ("programming", "Write a complete tutorial with Python examples on designing an append-only event log that supports recovery after interrupted writes, including tests and an explanation of limitations."),
    ("programming", "Explain how to implement a small reproducible scientific experiment pipeline in Python, including data validation, deterministic seeds, configuration, artifact management, error handling and reporting."),
    ("programming", "Develop an example of a simple command-line tool that compares two CSV files by key, reports additions, deletions and changes, handles malformed rows, and has clear tests."),
    ("programming", "Explain a practical approach to profiling a Python application that performs both CPU and GPU work, interpreting wall time, synchronization, memory, throughput, and benchmark fairness."),
)

def fast_cases():
    out = []
    rng = random.Random(16050)
    for i in range(10):
        a,b = rng.randint(12,99),rng.randint(2,12)
        out.append(("arithmetic", f"What is {a} multiplied by {b}?", str(a*b)))
    for i in range(10):
        a,b,c = rng.sample(range(10,100),3)
        out.append(("reasoning", f"Which is the largest integer: {a}, {b}, {c}?", str(max(a,b,c))))
    for country,city in [("France","Paris"),("Japan","Tokyo"),("Italy","Rome"),("Canada","Ottawa"),("Egypt","Cairo"),("Norway","Oslo"),("Spain","Madrid"),("Portugal","Lisbon"),("Greece","Athens"),("Finland","Helsinki")]:
        out.append(("knowledge",f"What is the capital of {country}?",city))
    for word in ["planet","garden","window","silver","orange","forest","pencil","bridge","winter","camera"]:
        out.append(("extraction",f"Return the first three letters of the word {word}.",word[:3]))
    for i in range(10):
        a,b = rng.randint(1,20),rng.randint(1,20)
        out.append(("code",f"What integer does Python expression ({a} + {b}) % 7 evaluate to?",str((a+b)%7)))
    return out

def cases(suite):
    if suite=="confirmation":return [(group,q,None) for group,qs in CONFIRMATION.items() for q in qs]
    if suite=="longform":return [(group,q,None) for group,q in LONG_FORM]
    if suite=="fast":return fast_cases()
    raise ValueError(suite)

def case_digest(suite):
    return hashlib.sha256(json.dumps(cases(suite),ensure_ascii=False,separators=(",",":")).encode()).hexdigest()

def repeated_windows(ids,n=8):
    if n<1:raise ValueError("invalid ngram width")
    count=max(0,len(ids)-n+1)
    if not count:return 0.,0
    distinct=len({tuple(ids[i:i+n]) for i in range(count)})
    return (count-distinct)/count,count

def repetition(ids,eos,limit):
    r4,_=repeated_windows(ids,4);r8,windows=repeated_windows(ids,8)
    tail=ids[-512:]
    period=next((k for k in range(1,len(tail)//2+1) if tail[k:]==tail[:-k]),None)
    return dict(repeated4=r4,repeated8=r8,windows8=windows,
        stratum="low" if r8<.1 else "medium" if r8<.5 else "high",
        eos_terminated=bool(ids and ids[-1] in eos),length_limited=bool(len(ids)>=limit and (not ids or ids[-1] not in eos)),
        tail_period=period,unique_token_ratio=len(set(ids))/max(1,len(ids)))

def quality_starts(tokens,horizon,stride=1,max_repeat=.25,history=64):
    """Filter training windows in locally repetitive regions using only that
    document. No filtering of the final evaluation workloads."""
    if min(horizon,stride,history)<1 or not 0<=max_repeat<=1:raise ValueError("invalid window filter")
    seen=set();prefix=[0]
    for i in range(len(tokens)):
        gram=tuple(tokens[i-7:i+1]) if i>=7 else None
        repeat=gram is not None and gram in seen
        if gram is not None:seen.add(gram)
        prefix.append(prefix[-1]+int(repeat))
    out=[]
    for i in range(0,max(0,len(tokens)-horizon),stride):
        left=max(7,i-history+1);right=i+horizon+1
        ratio=(prefix[right]-prefix[left])/max(1,right-left) if right>left else 0.
        if ratio<=max_repeat:out.append(i)
    return out
