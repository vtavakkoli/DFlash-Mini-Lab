"""Versioned, topic-disjoint synthetic corpus. No evaluation prompts are used."""
import random
import hashlib
import json

# Diverse instruction, continuation, technical, reasoning and everyday domains.
TOPICS=(
"distributed databases","solar cells","linear regression","bee pollination","marine navigation","public libraries",
"medieval trade","soil nutrients","compiler optimization","supply chains","robot sensors","water treatment",
"musical acoustics","cloud storage","urban planning","plant roots","desert ecology","bridge engineering",
"probability distributions","language acquisition","digital photography","food preservation","renewable grids",
"network protocols","ocean currents","microbial fermentation","financial accounting","meteorology","map projections",
"color perception","computer graphics","materials testing","sustainable agriculture","history of printing",
"electric motors","packet routing","museum conservation","database indexing","thermal insulation","optical lenses",
"astronomical spectroscopy","soil erosion","circuit design","public transport","formal logic","memory management",
"parallel programming","recycling metals","water cycles","flood management","laboratory calibration","tree growth",
"statistical sampling","software testing","digital archives","energy efficiency","automated warehouses","bicycle mechanics",
"information retrieval","signal filtering","coastal habitats","stereo vision","time measurement","risk assessment",
"numerical integration","operating systems","molecular bonds","ant colonies","climate modeling","garden irrigation",
"batteries","satellite communications","market design","sound recording","mineral formation","traffic simulation",
"geometric proofs","data visualization","machine maintenance","medieval architecture","forest management",
"sewing patterns","air filtration","surface chemistry","instrument tuning","textile manufacturing","ice formation",
"animation techniques","radio astronomy","grain storage","wildlife monitoring","agricultural drones","glassmaking",
"semantic indexing","thermodynamic cycles","river transport","robotic grasping","renewable materials","urban drainage",
"optical fibers","software deployment","structural vibration","land surveying","differential equations","pedagogical assessment",
"natural pigments","rainwater harvesting","community gardens","ocean mapping","chemical equilibrium","queueing systems",
"statistical mechanics","tree search","neural networks","digital logic","magnetic fields","distributed scheduling",
"electrochemistry","museum cataloging","optimization theory","indoor lighting","water pumps","translation workflows")
TEMPLATES=(
("Explain {} in a detailed lesson with concrete examples and definitions.",True),
("Write a practical step-by-step guide to {} with tradeoffs and troubleshooting.",True),
("Compare three approaches to {} in a structured explanatory article.",True),
("Create an interview dialogue about {} with substantial answers.",True),
("Discuss the history, current uses, and future of {}.",True),
("Write a coherent essay on {} for a general audience.",True),
("A technical introduction to {} begins with",False),
("The advantages and limitations of {} include",False),
("An illustrated textbook chapter about {} would explain",False),
("Write a study guide about {} with worked examples and quiz answers.",True),
("Write a fictional conversation between two engineers discussing {}.",True),
("Describe how to evaluate a project involving {} using measurable criteria.",True),
("Prepare a detailed teaching outline for {} including common errors.",True),
("Explain how {} connects to mathematics, society, and technology.",True),
("Write a structured report about {} with recommendations and limitations.",True),
("In a classroom discussion about {}, a student asks",False))

CONFIRM_TOPICS=("avian migration","rubber vulcanization","sundial geometry","cave ecosystems",
    "paleographic dating","silk weaving","turbine blade cooling","maritime insurance",
    "topological sorting","archaeological stratigraphy")
CONFIRM_TEMPLATES=("Write a clear technical introduction to {}.",
    "Explain {} with a concrete example and a limitation.",
    "Describe the main principles and practical uses of {}.",
    "Compare common misconceptions about {} with the facts.",
    "Prepare a detailed mini-lesson about {} for a beginner.")


def splits(seed):
    rng=random.Random(seed)
    topics=list(TOPICS);rng.shuffle(topics)
    result={}
    for name,group in (("train",topics[:86]),("calibration",topics[86:104]),("validation",topics[104:])):
        pairs=[(template.format(topic),chat) for topic in group for template,chat in TEMPLATES]
        rng.shuffle(pairs)
        result[name]=pairs
    return result


def confirmation_cases():
    return [("confirmation",t.format(x),None) for x in CONFIRM_TOPICS for t in CONFIRM_TEMPLATES]


def manifest(seed):
    return {"schema":"v25-corpus-1","seed":seed,"prompt_counts":{k:len(v) for k,v in splits(seed).items()},
            "sha256":hashlib.sha256(json.dumps(splits(seed),sort_keys=True).encode()).hexdigest(),
            "confirmation_sha256":hashlib.sha256(json.dumps(confirmation_cases()).encode()).hexdigest()}
