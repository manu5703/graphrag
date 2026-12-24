"""Build eval/real_questions.jsonl from the gold answers below and check every fact against the parsed protocol text.

    python eval/build_real_questions.py     # needs data/real/chunks.jsonl (CORPUS=real chunk.py)
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval import normalize  # noqa: E402

rows = [json.loads(l) for l in open(ROOT / "data/real/chunks.jsonl")]
text = defaultdict(str)
heading = {}
for r in rows:
    m0 = r["metadata"]
    heading[f"{m0['doc_number']}@{m0['version']}#{m0['section']}"] = m0["heading_path"].split(" > ")[-1]
for r in rows:
    m = r["metadata"]
    text[f"{m['doc_number']}@{m['version']}#{m['section']}"] += "\n" + r["text"]
status = {f"{r['metadata']['doc_number']}@{r['metadata']['version']}": r["metadata"]["status"] for r in rows}

VOS, SOFVEL = "Voclosporin ophthalmic solution", "Sofosbuvir/velpatasvir"
DRY_EYE = ["AUR-VOS-2017-01", "AUR-VOS-2019-01"]
HEP_C = ["GS-US-342-1522", "GS-US-342-2097"]


def e(ref):
    doc, section = ref.split("#")
    number, version = doc.split("@")
    return {"doc_number": number, "version": version, "section": section}


def q(category, question, expected, must, *, product=None, forbidden=(), modality=None, trial=None,
      options=None, answerable=True, note=None, accept=None):
    item = {
        "category": category, "question": question, "scope_given": {"product": product},
        "needs_clarification": options is not None, "clarify_on": ["trial"] if options else [],
        "valid_options": {"trial": options} if options else None,
        "clarification_reply": {"trial": trial} if trial else None,
        "answerable": answerable, "expected": [e(x) for x in expected], "must_contain": must,
        "modality": modality, "forbidden": list(forbidden),
    }
    if note:
        item["note"] = note
    if accept:  # unanswerable, but this explanation also handles it: (sections, facts)
        item["accept"] = {"expected": [e(x) for x in accept[0]], "must_contain": accept[1]}
    return item


Q = [
    # ---------- scoped: one trial, named by drug, indication or number; answer in the effective version ----------
    q("scoped", "What HbA1c range is required at study entry in the dulaglutide study?",
      ["H9X-MC-GBGE@2#5.1"], ["7.0%", "9.5%"], product="Dulaglutide", forbidden=["H9X-MC-GBGE v1"]),
    q("scoped", "Which dulaglutide doses are compared with placebo in study H9X-MC-GBGE, and how often are they given?",
      ["H9X-MC-GBGE@2#6.1"], ["1.5 mg", "0.75 mg", "once weekly"], product="Dulaglutide", forbidden=["H9X-MC-GBGE v1"]),
    q("scoped", "What serum calcitonin value at Week 24 means a dulaglutide patient should immediately undergo additional endocrine assessment?",
      ["H9X-MC-GBGE@2#8.2.2.3"], ["35 pg/mL"], product="Dulaglutide", forbidden=["H9X-MC-GBGE v1"]),
    q("scoped", "How long are samples retained after the last patient visit in the dulaglutide SGLT2 study?",
      ["H9X-MC-GBGE@2#8.8"], ["15 years"], product="Dulaglutide", forbidden=["H9X-MC-GBGE v1"]),
    q("scoped", "Which doses of baricitinib are tested in the atopic dermatitis study?",
      ["I4V-MC-JAHG@4#6.1"], ["2 mg", "4 mg"], product="Baricitinib", forbidden=["I4V-MC-JAHG v0"]),
    q("scoped", "What QIDS-SR16 finding requires a patient in the baricitinib atopic dermatitis study to be discontinued?",
      ["I4V-MC-JAHG@4#8.4.6"], ["Item 12"], product="Baricitinib", forbidden=["I4V-MC-JAHG v0"], modality="should",
      note="New in amendment (d); the original protocol has no QIDS-SR16 stopping rule."),
    q("scoped", "In the baricitinib atopic dermatitis study, what HBV DNA result means the patient should be referred to a hepatology specialist?",
      ["I4V-MC-JAHG@4#8.4.5"], ["29 IU/mL", "hepatology"], product="Baricitinib", forbidden=["I4V-MC-JAHG v0"]),
    q("scoped", "What age-banded doses of buccal midazolam are given in SHP615-301?",
      ["SHP615-301@3#7.1.2"], ["2.5", "7.5", "10 mg"], product="Midazolam oromucosal solution", forbidden=["SHP615-301 v0"]),
    q("scoped", "How many children will be enrolled in the buccal midazolam status epilepticus study, and what corrected gestational age must they have?",
      ["SHP615-301@3#3.1"], ["25", "52 weeks"], product="Midazolam oromucosal solution", forbidden=["SHP615-301 v0"]),
    q("scoped", "What daily fluid restriction does the standard arm of the FRESH-UP heart failure trial use?",
      ["NL75112.091.20@4.4#5.1"], ["1500"], product="Fluid restriction", forbidden=["NL75112.091.20 v2"]),
    q("scoped", "Below which sodium concentration are heart failure patients excluded from the FRESH-UP study?",
      ["NL75112.091.20@4.4#4.3"], ["130"], product="Fluid restriction", forbidden=["NL75112.091.20 v2"]),

    # ---------- shared: two trials for the indication, but both say the same thing ----------
    q("shared", "At what temperature must SOF/VEL tablets be stored in the sofosbuvir/velpatasvir hepatitis C studies?",
      ["GS-US-342-1522@1#5.2.3", "GS-US-342-2097@1#5.2.3"], ["25°C"], product=SOFVEL,
      note="Both trials give the same rule, so no clarifying question is needed."),
    q("shared", "What Schirmer Tear Test score is required for inclusion in the voclosporin dry eye studies?",
      ["AUR-VOS-2017-01@3#5.2", "AUR-VOS-2019-01@3#5.3"], ["1 mm", "10 mm"], product=VOS,
      forbidden=["AUR-VOS-2017-01 v1", "AUR-VOS-2017-01 v2"],
      note="Both trials give the same range, so no clarifying question is needed."),

    # ---------- version: the effective version changed the answer; the retired one must not be cited ----------
    q("version", "How many patients will be enrolled in the baricitinib atopic dermatitis study I4V-MC-JAHG?",
      ["I4V-MC-JAHG@4#9.1"], ["120"], product="Baricitinib", forbidden=["I4V-MC-JAHG v0"],
      note="The original protocol planned 90 patients (72 completers)."),
    q("version", "Is an interim analysis planned in the baricitinib atopic dermatitis study?",
      ["I4V-MC-JAHG@4#9.8"], ["not planned"], product="Baricitinib", forbidden=["I4V-MC-JAHG v0"],
      note="The original protocol said an interim analysis may be conducted."),
    q("version", "How many completers per arm give the dulaglutide SGLT2 study 90% power?",
      ["H9X-MC-GBGE@2#9.1"], ["120"], product="Dulaglutide", forbidden=["H9X-MC-GBGE v1"],
      note="Version 1 (amendment a) said 101 completers per arm."),
    q("version", "How many subjects will be randomized in AUR-VOS-2017-01?",
      ["AUR-VOS-2017-01@3#5.1"], ["90"], product=VOS, forbidden=["AUR-VOS-2017-01 v1"],
      note="Version 1 planned 60 subjects, 30 per group. Naming the protocol means no clarification."),
    q("version", "At which visits is the Schirmer Tear Test performed in protocol AUR-VOS-2017-01?",
      ["AUR-VOS-2017-01@3#8.1.1.4"], ["Visit 1", "Visit 4", "Visit 5"], product=VOS,
      forbidden=["AUR-VOS-2017-01 v1", "AUR-VOS-2017-01 v2"],
      note="Version 3 added Visit 4; versions 1 and 2 test at Visits 1 and 5 only."),
    q("version", "How many heart failure patients will the FRESH-UP study include?",
      ["NL75112.091.20@4.4#preamble"], ["506"], product="Fluid restriction", forbidden=["NL75112.091.20 v2"],
      note="Version 2.0 said n=498."),

    # ---------- history: the question asks for an older version or a change ----------
    q("history", "In I4V-MC-JAHG, how did the body surface area inclusion criterion change between the original protocol and amendment (d)?",
      ["I4V-MC-JAHG@0#5.1", "I4V-MC-JAHG@4#5.1"], [">10%", "≥10%"], product="Baricitinib"),
    q("history", "What statistical power and type of test did the original I4V-MC-JAHG protocol use for its sample size?",
      ["I4V-MC-JAHG@0#9.1"], ["80%", "1-sided"], product="Baricitinib"),
    q("history", "How many completers per arm did version 1 of H9X-MC-GBGE say the study needed?",
      ["H9X-MC-GBGE@1#9.1"], ["101"], product="Dulaglutide"),
    q("history", "How many subjects did version 1 of AUR-VOS-2017-01 plan to randomize?",
      ["AUR-VOS-2017-01@1#5.1"], ["60"], product=VOS),
    q("history", "What sample size did version 2.0 of the FRESH-UP protocol NL75112.091.20 state?",
      ["NL75112.091.20@2#preamble"], ["498"], product="Fluid restriction"),

    # ---------- graph: version chain questions ----------
    q("graph", "What replaced version 2 of protocol AUR-VOS-2017-01?",
      ["AUR-VOS-2017-01@3#preamble"], ["version 3"]),
    q("graph", "Which amendment of protocol SHP615-301 is currently in effect?",
      ["SHP615-301@3#preamble"], ["Amendment 3"]),
    q("graph", "What is the current version of the FRESH-UP protocol NL75112.091.20?",
      ["NL75112.091.20@4.4#preamble"], ["4.4"]),

    # ---------- clarify: two effective trials for the indication, and the answer differs ----------
    q("clarify", "How many subjects will be randomized in the voclosporin dry eye study?",
      ["AUR-VOS-2019-01@3#5.1"], ["505"], product=VOS, trial="AUR-VOS-2019-01", options=DRY_EYE,
      forbidden=["AUR-VOS-2017-01"]),
    q("clarify", "How long is the treatment period in the voclosporin dry eye study?",
      ["AUR-VOS-2017-01@3#4.1"], ["28"], product=VOS, trial="AUR-VOS-2017-01", options=DRY_EYE,
      forbidden=["AUR-VOS-2019-01", "AUR-VOS-2017-01 v1", "AUR-VOS-2017-01 v2"]),
    q("clarify", "What is the primary efficacy endpoint of the voclosporin dry eye study?",
      ["AUR-VOS-2019-01@3#6.1.1"], ["10 mm", "Week 4"], product=VOS, trial="AUR-VOS-2019-01", options=DRY_EYE,
      forbidden=["AUR-VOS-2017-01"]),
    q("clarify", "What are subjects randomized to in the voclosporin dry eye study?",
      ["AUR-VOS-2017-01@3#4.1", "AUR-VOS-2017-01@3#5.1"], ["Restasis"], product=VOS, trial="AUR-VOS-2017-01",
      options=DRY_EYE, forbidden=["AUR-VOS-2019-01", "AUR-VOS-2017-01 v1", "AUR-VOS-2017-01 v2"]),
    q("clarify", "How many subjects will be enrolled in the sofosbuvir/velpatasvir hepatitis C study?",
      ["GS-US-342-2097@1#4.1"], ["200"], product=SOFVEL, trial="GS-US-342-2097", options=HEP_C,
      forbidden=["GS-US-342-1522"]),
    q("clarify", "How long is the screening window in the hepatitis C study, and when can it be extended?",
      ["GS-US-342-2097@1#6.2.1"], ["28 days", "42 days", "liver biopsy"], trial="GS-US-342-2097", options=HEP_C,
      forbidden=["GS-US-342-1522"]),
    q("clarify", "What treatment regimen do subjects receive in the sofosbuvir/velpatasvir hepatitis C study?",
      ["GS-US-342-1522@1#3.3"], ["400 mg", "12 weeks"], product=SOFVEL, trial="GS-US-342-1522", options=HEP_C,
      forbidden=["GS-US-342-2097"]),
    q("clarify", "What proportion of subjects in the hepatitis C study may have cirrhosis?",
      ["GS-US-342-1522@1#4.1"], ["20%"], trial="GS-US-342-1522", options=HEP_C, forbidden=["GS-US-342-2097"],
      note="GS-US-342-2097 enrolls only subjects with compensated cirrhosis."),

    # ---------- unanswerable ----------
    q("unanswerable", "How is tumour response assessed with RECIST criteria?", [], [], answerable=False),
    q("unanswerable", "What baricitinib dose do adolescents aged 12 to 17 receive in the atopic dermatitis study?", [], [],
      product="Baricitinib", answerable=False, accept=(["I4V-MC-JAHG@4#5.1"], ["18 years"]),
      note="The study enrolls adults only: \"not found\" and \"adults only (at least 18 years)\" are both correct."),
    q("unanswerable", "What insulin glargine titration algorithm is used in the dulaglutide study?", [], [],
      product="Dulaglutide", answerable=False, forbidden=["H9X-MC-GBGE"],
      note="Trap: insulin glargine appears only in the reference list."),
    q("unanswerable", "What daily sodium limit in grams are FRESH-UP patients given?", [], [],
      product="Fluid restriction", answerable=False, forbidden=["NL75112.091.20"],
      note="Trap: the protocol mentions sodium-restriction advice but gives no limit."),
    q("unanswerable", "What MRI schedule is used for brain imaging in the buccal midazolam status epilepticus study?", [], [],
      product="Midazolam oromucosal solution", answerable=False, forbidden=["SHP615-301"]),
]

# Protocols repeat facts (synopsis, design, statistics), so any section of the same version
# that states every required fact is also a correct source. Not for graph or shared questions:
# "version 3" is in every chunk header, and shared answers come from two trials by design.
WIDEN = {"scoped", "version", "history"}
# Matches checked by hand and rejected: the number is about something else ("within 90 days").
NOT_A_SOURCE = {"r15": {"8.5.2"}, "r17": {"7.7.1", "8.1.1.3", "9.3.3"}, "r23": {"7.7.1", "8.1.3.1"}, "r09": {"1.4"}}
added = {}
for i, item in enumerate(Q, 1):
    item["id"] = f"r{i:02d}"
    if item["category"] not in WIDEN:
        continue
    versions = {(x["doc_number"], x["version"]) for x in item["expected"]}
    have = {f"{x['doc_number']}@{x['version']}#{x['section']}" for x in item["expected"]}
    for sid in sorted(text):
        doc, sec = sid.split("#")
        number, version = doc.split("@")
        if ((number, version) in versions and sid not in have and not sec.startswith("A")
                and sec not in NOT_A_SOURCE.get(item["id"], set())
                and "REFERENCE" not in heading[sid].upper()
                and all(normalize(f) in normalize(text[sid]) for f in item["must_contain"])):
            item["expected"].append(e(sid))
            added.setdefault(item["id"], []).append(f"§{sec}")

problems = []
for item in Q:
    for x in item["expected"]:
        ref = f"{x['doc_number']}@{x['version']}#{x['section']}"
        if ref not in text:
            problems.append(f"{item['id']}: no section {ref}")
    joined = "\n".join(text[f"{x['doc_number']}@{x['version']}#{x['section']}"] for x in item["expected"])
    for fact in item["must_contain"]:
        if normalize(fact) not in normalize(joined):
            problems.append(f"{item['id']}: fact {fact!r} not in expected text")
    if "accept" in item:
        joined = "\n".join(text[f"{x['doc_number']}@{x['version']}#{x['section']}"] for x in item["accept"]["expected"])
        problems += [f"{item['id']}: accepted fact {f!r} not in its section" for f in item["accept"]["must_contain"]
                     if normalize(f) not in normalize(joined)]
    if item["category"] == "version":
        for x in item["expected"]:
            if status[f"{x['doc_number']}@{x['version']}"] != "effective":
                problems.append(f"{item['id']}: expected version is not effective")

order = ["id", "category", "question", "scope_given", "needs_clarification", "clarify_on", "valid_options",
         "clarification_reply", "answerable", "expected", "must_contain", "modality", "forbidden", "accept", "note"]
out = ROOT / "eval/real_questions.jsonl"
out.write_text("".join(json.dumps({k: item[k] for k in order if k in item}, ensure_ascii=False) + "\n" for item in Q))
print(f"{len(Q)} questions written to {out.relative_to(ROOT)}")
from collections import Counter
print(dict(Counter(item["category"] for item in Q)))
print("problems:", problems or "none")
for qid, secs in added.items():
    print(f"  {qid} also: {', '.join(secs)}")
