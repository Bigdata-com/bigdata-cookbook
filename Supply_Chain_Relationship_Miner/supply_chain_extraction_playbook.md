# Playbook: grounded supply-chain extraction with Bigdata.com

How to build a company's supply-chain relationships (suppliers, customers, competitors, partners) from Bigdata.com, with a confidence score and document-level grounding for every row.

This is a step-by-step account of the run that produced the Boeing file: 122 rows, 117 counterparties, 20 relationship searches, about $3.19 of model cost for the research. Follow it in order. Most weak runs fail at Phases 1, 3 and 5, so those phases are the longest.

---

## 0. Why a weak run gets less than half of this

| Failure | What it looks like | Fix in this playbook |
| --- | --- | --- |
| Generic queries | "Boeing suppliers" run once or twice | Phase 1: a query plan built from knowledge of the company |
| Too few searches | Stops after 5 to 8 searches | Phase 2: about 20 searches for a large cap, one aspect each |
| Reading for the target only | A chunk about an airline order yields one airline, though it names five | Phase 3: harvest every counterparty from every chunk |
| Combined queries | Ten airlines in one query returns 0 results | Phase 2: one focus per call |
| No gap check | Never asks "which categories are still empty?" | Phase 4: coverage check, then follow-up searches |
| Weak entity matching | Names left without IDs, or matched to the wrong company | Phase 5: find_securities or find_entities, verify the ambiguous ones, drop the unmatched |
| Prose instead of a log | Findings kept in the conversation and summarised at the end | Phase 3: one JSON line per finding, written as you read |

Set expectations: "100% precision and 100% recall" is the aim, not something you can prove. Much of a supply chain is never disclosed publicly. Aim for every row being correct, and for no major, publicly reported relationship being missing.

---

## 1. Plan the searches from what you know about the company

Do this before any search. Write a short map of the company. The searches come from this map, not from generic supply-chain sentences.

**1.1 Resolve the source company.** Call `find_securities` with the company name and record its `rp_entity_id` (Boeing: `55438C`). Every search filters on it.

**1.2 Write the company map.** Cover:

- **Segments and products:** for Boeing, Commercial Airplanes (737 MAX, 767, 777/777X, 787), Defense, Space & Security (F-15, KC-46, P-8, Apache, Chinook, T-7A, MQ-25, MQ-28, E-7), Global Services, space (Starliner, SLS, ULA).
- **What it buys:** engines, aerostructures (fuselages, wings), composites, titanium and forgings, avionics, interiors (seats, galleys, lavatories), landing gear, fasteners.
- **Who buys from it:** airlines, lessors, freight carriers, the US government (Air Force, Navy, Army, NASA), foreign governments and air forces.
- **Who it competes with:** in commercial aircraft, defense, space and services separately.
- **How it partners:** joint ventures, teaming agreements, industrial partners on programs, training and services alliances.

**1.3 Turn the map into specific queries.** Each query names a program, an input or a buyer class, and where you know them, the likely counterparties. Compare:

- Weak: "Companies that supply Boeing."
- Strong: "Engine makers supplying engines for Boeing 787 Dreamliner and 777X: Rolls-Royce Trent 1000, GE9X, GEnx."
- Strong: "Japanese and Korean heavy industry partners building wings and fuselage sections for Boeing 787 and 777X (MHI, Kawasaki, Subaru, Korean Air Aerospace, Leonardo)."

Naming the counterparties you expect pulls the embedding toward the chunks that state those links. Treat the named ones as hypotheses to confirm, never as findings.

---

## 2. Run the searches

**Settings used for every relationship search:**

- `bigdata_search` in **fast mode** with explicit filters. Smart mode was not used for Boeing.
- **Entity filter:** the source company's ID (`55438C`), `any_of`.
- **Time filter:** the last 12 months (here 2025-12-01 to 2026-12-01).
- **Max excerpts:** 20 to 30 for broad queries, 8 to 15 for narrow ones.
- **Optional filters:** a document category (filings and transcripts only) for disclosure language; a keyword filter (`"agreement"`, `"777X"`, `"order"`) when the query needs a specific term.

**Rules:**

1. **One focus per call.** Queries 13 and 19 below listed many airlines in one query and returned 0 results. The same airlines searched one at a time (queries 14 and 20) returned evidence.
2. **Natural-language sentences**, written the way the evidence itself would read.
3. **Cover every branch of the map**: each relationship type, each segment, and both sides of each relationship (what the company buys and what it sells).
4. **Include one disclosure search** restricted to filings and transcripts, using the language suppliers use about a big customer: "Boeing is our largest customer and accounted for a significant percentage of our net sales." It finds suppliers that news never mentions.

**The 20 Boeing searches, as a worked example:**

| # | Query | Extra filter | Max | Returned |
| --- | --- | --- | --- | --- |
| 1 | Boeing suppliers that provide parts, components, engines or fuselages for Boeing aircraft | none | 25 | yes |
| 2 | Engine makers supplying engines for Boeing 787 Dreamliner and 777X: Rolls-Royce Trent 1000, GE9X, GEnx | none | 20 | yes |
| 3 | Airline places firm order for Boeing 737 MAX jets | none | 30 | yes |
| 4 | Airline or lessor orders Boeing 787 Dreamliner or 777X or 777-8 Freighter widebody jets | none | 30 | yes |
| 5 | Boeing awarded defense contract by U.S. Air Force, U.S. Navy, U.S. Army, Pentagon or NASA | none | 30 | yes |
| 6 | Boeing partnership, joint venture, teaming agreement or collaboration with another company | none | 30 | yes |
| 7 | Foreign government or international air force orders Boeing military aircraft, helicopters, missiles or tankers | none | 30 | yes |
| 8 | Boeing is our largest customer and accounted for a significant percentage of our net sales | filings and transcripts only | 30 | yes |
| 9 | Japanese and Korean heavy industry partners building wings and fuselage sections for Boeing 787 and 777X (MHI, Kawasaki, Subaru, Korean Air Aerospace, Leonardo) | none | 25 | yes |
| 10 | Company signs long-term supply agreement or contract extension with Boeing to supply components, systems or materials | keyword "agreement" or "contract" | 30 | yes |
| 11 | Aerospace suppliers exposed to Boeing production rates: Howmet, TransDigm, Woodward, Moog, Triumph, Collins Aerospace, Senior plc, Melrose GKN, Carpenter, ATI | none | 30 | yes |
| 12 | Chinese airlines and China Aviation Supplies order Boeing jets after US-China trade deal; COMAC C919 competition with Boeing | none | 20 | yes |
| 13 | Emirates, IAG British Airways, Cathay Pacific, El Al, flydubai, American Airlines, ANA, WestJet, Norwegian order or take delivery of Boeing aircraft | none | 25 | **0** |
| 14 | Emirates 777X order and delivery timeline | keyword "777X" or "777-9" | 15 | yes |
| 15 | Boeing space and launch: United Launch Alliance, Starliner, SLS core stage, SpaceX competition, satellites | none | 20 | yes |
| 16 | International defense customers buying Boeing P-8, F-15, Apache, Chinook, KC-46 or E-7: Germany, India, Norway, Saudi Arabia, Israel, Poland, Australia, South Korea | none | 25 | yes |
| 17 | Boeing supplier delays: seats, interiors, lavatories, galleys, avionics and landing gear holding up 787 and 777X; Collins Aerospace, Safran, Jamco | none | 20 | yes |
| 18 | Boeing T-7A Red Hawk partner Saab and MH-139 Grey Wolf partner Leonardo; MQ-28 Ghost Bat Royal Australian Air Force | none | 12 | yes |
| 19 | American Airlines, United Airlines, IAG, Air Canada, WestJet, Norwegian or ANA order Boeing 737 MAX or 787 | keyword "order(s/ed)" | 15 | **0** |
| 20 | American Airlines Boeing 737 MAX and 787 deliveries and orders | keyword "American Airlines" | 8 | yes |

Queries 13 and 19 are the failure case: rerun them as one search per airline. Queries 11, 9 and 16 show the right way to name expected counterparties: inside one topical question, not as a bare list.

---

## 3. Harvest every counterparty from every chunk

This is the step that multiplies yield. The 20 searches produced **157 evidence lines** because each chunk was read for every company or organization it links to the source, not just the one the query was about. An order roundup naming five airlines gives five customer lines. A supplier's earnings call can name a competitor and a partner as well.

**3.1 For each chunk, ask of every named company or organization:**

1. Does the text **state** a relationship with the source company? A co-mention is not a relationship.
2. What **type** is it, from the source company's point of view?
3. How **strong** is the evidence?
4. What is the **one-line detail**: what flows, which program, what was signed?

**3.2 Relationship types (direction relative to the source company):**

| Type | Use when the text says | Boeing examples |
| --- | --- | --- |
| supplier | The counterparty provides goods, materials, components, engines or services **to** the source | Spirit AeroSystems (fuselages), Hexcel (composites), GE Aerospace (engines) |
| customer | The counterparty **buys from** the source: orders, deliveries, contracts awarded to the source | airlines and lessors ordering jets, US Air Force contracts, foreign air forces |
| competitor | The text says they compete, or names them as rivals in the same market | Airbus, COMAC, SpaceX (launch), Lockheed Martin (defense bids) |
| partner | Joint development or a joint venture, a teaming agreement on a bid, co-marketing, a strategic alliance with no paid delivery | Saab (T-7A), Leonardo (MH-139), ULA (JV with Lockheed) |

Edge cases:

- A government agency awarding a contract is a **customer**, of entity type **organization**.
- A lessor ordering aircraft is a **customer**, even though airlines fly the jets.
- "Partner" in a press release does not settle the type. If one party delivers goods or services for money, it is **supply**.
- One counterparty can have **two types**, such as Leonardo as partner (MH-139) and supplier (787 fuselage sections). Keep a separate line for each.
- An acquired supplier stays a supplier for the evidence period. Note the acquisition in the detail, as with Spirit AeroSystems, acquired 2025-12-08.

**3.3 Evidence strength:**

| Level | Meaning | Base confidence |
| --- | --- | --- |
| explicit-primary | The relationship is the subject of the text and stated as fact: a contract, order, delivery or supply agreement, or a filing that names the counterparty | 0.90 |
| explicit-secondary | Stated as fact, but in passing or in a list ("engines from CFM, avionics from Honeywell") | 0.75 |
| implied | Clear from context but not stated ("the 787 seat maker" plus a named company elsewhere in the text) | 0.55 |
| indirect | Through an intermediary, such as a subsidiary, JV or program consortium | 0.50 |
| prospective | MoU, talks, a planned or considered order, an expected award | 0.45 |

**3.4 Reject:**

- Co-mentions: two companies in the same article or list with no stated link.
- Analyst speculation ("could benefit from Boeing's ramp").
- Consortium or index membership with no stated role.
- A deal credited to the wrong group entity. Record the entity the text names.
- Evidence dated outside the window.

**3.5 Write the evidence log as you go.** One JSON line per (counterparty, type, finding) in `evidence.jsonl`, never prose in the conversation:

```json
{"entity":"Spirit AeroSystems Holdings Inc.","type":"supplier","detail":"Largest supplier; 737 fuselages, 767/777/787 structures; acquired by Boeing 2025-12-08","docs":["9FA56E2477194EC2711AE002A03CD4E4","100D1233FC5B9FF2252F81CA4A7E0137"],"dates":["2025-12-08","2026-11-19"],"strength":"explicit-primary"}
```

- `docs` holds Bigdata.com document IDs exactly as returned: 32 uppercase hex characters.
- `dates` are the documents' publication dates.
- Use the counterparty's full legal name as the document gives it; it helps the ID matching in Phase 5.

---

## 4. Check coverage and fill the gaps

After the first pass, compare the evidence log with the company map from Phase 1.

1. **Count by type and branch.** Which segments and inputs have no supplier yet? Which buyer classes have no customer? Is every major competitor there?
2. **Search for each gap on its own.** Name the specific counterparty and program: "Emirates 777X order and delivery timeline." One focus per call.
3. **Search from the counterparty's side** when the source company's tag misses it. Filter on the counterparty's ID and put the source company in the query text, because some documents are not tagged with the source company.
4. **Stop** when two follow-up searches in a row add no new counterparty, or the budget is spent (about 25 searches for a large cap).

---

## 5. Match every counterparty to an rp_entity_id

A row without an `rp_entity_id` is incomplete. Match it or drop it.

1. **Companies:** call `find_securities` with the name as the evidence gives it.
2. **Organizations** (governments, air forces, agencies, NASA): call `find_entities`.
3. **Several candidates:** pick by country, sector and name. If still unsure, run a short fast search filtered on the candidate ID with the relationship as query text. The right entity returns the same evidence. This is how Riyadh Air was confirmed.
4. **Keep the entity the evidence names**, not its parent: GE Aerospace, not General Electric; CFM International Inc. (`HAE224`), noting that the French CFM International SA is `3BWAJ0`.
5. **No match: drop the row** and log why. For example, "Vaero" matched only an unrelated software firm, so it was dropped.
6. **Record every result** in `ids.tsv` (name, ID, match note), such as `Korean Air Lines Co. Ltd.	3D6790	matched (Korean Air Co. Ltd.)`.

---

## 6. Aggregate and score

Group the evidence by (counterparty, type). For each group:

- `document_ids`: the union of documents, deduplicated.
- `evidence_strength`: the strongest level among its lines.
- `confidence = min(0.99, base[strength] + min(0.08, 0.02 × (n_documents − 1)))`, so each extra independent document adds 0.02, up to +0.08.
- `relationship_summary`: the details joined with "; ".
- `earliest_evidence_date` and `latest_evidence_date` from the dates.

The script used for Boeing:

```python
import json, re, csv, collections
rows = [json.loads(l) for l in open('evidence.jsonl') if l.strip()]
ids = {l.split('\t')[0]: l.rstrip('\n').split('\t') for l in open('ids.tsv')}
BASE = {"explicit-primary":0.90,"explicit-secondary":0.75,"implied":0.55,"indirect":0.50,"prospective":0.45}
RANK = {"explicit-primary":5,"explicit-secondary":4,"implied":3,"indirect":2,"prospective":1}
ORG_KW = ["Navy","Air Force","Army","Department","Ministry","NASA","Armed Forces","Defence","Defense Forces"]
g = collections.OrderedDict()
for r in rows:
    e = g.setdefault((r["entity"], r["type"]), {"docs":[], "dates":[], "details":[], "strength":r["strength"]})
    for d in r["docs"]:
        assert re.fullmatch(r"[0-9A-F]{32}", d), d
        if d not in e["docs"]: e["docs"].append(d)
    e["dates"] += r["dates"]
    if r["detail"] not in e["details"]: e["details"].append(r["detail"])
    if RANK[r["strength"]] > RANK[e["strength"]]: e["strength"] = r["strength"]
out = []
for (ent, typ), e in g.items():
    name, rpid, note = (ids.get(ent, [ent, "", "not found"]) + ["", ""])[:3]
    if not rpid: continue                                  # no ID, no row
    ds = sorted(e["dates"]); assert ds[0] >= "2025-12-01", (ent, ds)
    n = len(e["docs"])
    out.append({"source_entity":"Boeing Co.","source_rp_entity_id":"55438C",
        "related_entity":ent,"related_rp_entity_id":rpid,"rp_entity_id_match":note,
        "entity_type":"organization" if any(k in ent for k in ORG_KW) else "company",
        "relationship_type":typ,"evidence_strength":e["strength"],
        "confidence":round(min(0.99, BASE[e["strength"]] + min(0.08, 0.02*(n-1))), 2),
        "relationship_summary":"; ".join(e["details"]),"n_documents":n,
        "document_ids":"|".join(e["docs"]),"earliest_evidence_date":ds[0],"latest_evidence_date":ds[-1],
        "example_url":"https://app.bigdata.com/documents/"+e["docs"][0]})
order = {"supplier":0,"customer":1,"competitor":2,"partner":3}
out.sort(key=lambda x: (order[x["relationship_type"]], -x["confidence"], x["related_entity"]))
with open('supply_chain_relationships.csv','w',newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print(len(out), collections.Counter(x["relationship_type"] for x in out))
```

**CSV columns:** source_entity, source_rp_entity_id, related_entity, related_rp_entity_id, rp_entity_id_match, entity_type, relationship_type, evidence_strength, confidence, relationship_summary, n_documents, document_ids, earliest_evidence_date, latest_evidence_date, example_url.

---

## 7. Quality checks before delivery

- [ ] Every `document_id` matches `[0-9A-F]{32}` (the script asserts it).
- [ ] Every date falls inside the window (the script asserts it).
- [ ] Every row has a `related_rp_entity_id`; unmatched counterparties are listed separately as dropped.
- [ ] There are no duplicate (counterparty, type) rows.
- [ ] Spot-check the direction on 10 random rows: is a "customer" really buying from the source?
- [ ] Spot-check the evidence on 5 rows by fetching the document with `bigdata_fetch_document`.
- [ ] The type counts look sane. A large manufacturer with no suppliers or no competitors means a branch was never searched.

---

## 8. Open-web fallback (for small or thinly covered companies)

Boeing needed none. RavenPack, a small private company, did: 21 of its 38 rows rely partly or wholly on the web.

- Use smart mode with the context "search the open web", only when the index runs dry for a branch.
- Web results come with a URL and **no document ID**, and sometimes no date. Store them as `urls` (dated) or `undated_urls` in the evidence line.
- Still match the counterparty with `find_securities` or `find_entities`. A web source does not excuse a missing ID.
- Score web-only rows lower: base − 0.15, plus 0.02 per extra URL up to +0.04. Undated web-only rows: base − 0.25.
- Add the columns `evidence_source` (bigdata_index, bigdata_index+open_web, open_web, open_web_undated), `web_urls` and `undated_web_urls`.
- Search by name when you suspect a specific competitor or partner. AlphaSense appeared as a RavenPack competitor only when searched on its own.

---

## 9. Calculate the model cost

1. Record token usage before starting and after finishing: input, cache write, cache read and output tokens.
2. Multiply the difference by the model's prices. For Opus 5.5 those are $4 per million input tokens, $20 per million output, $5 per million cache write and $0.20 per million cache read.
3. Report research cost separately from follow-up work such as ID matching and questions. For Boeing: $3.19 for the research, then $5.96 for ID matching and follow-up.
4. Keep the context short. In a long session most of the cost is cache reads of the growing conversation. Keep the state in `evidence.jsonl` and `ids.tsv`, not in the chat.

---

## 10. Benchmarks for a large cap

| Measure | Boeing |
| --- | --- |
| Relationship searches | 20 (+1 for the source ID) |
| Searches returning 0 results | 2, both combined multi-airline queries |
| Evidence lines | 157 |
| Rows (counterparties) | 122 (117) |
| By type | 64 customer, 34 supplier, 13 competitor, 11 partner |
| Evidence strength of lines | 110 explicit-primary, 32 explicit-secondary, 8 implied, 4 indirect, 3 prospective |
| Rows at confidence ≥ 0.75 | 108 |
| Research cost | $3.19 |

If a run on a comparable company ends with fewer than about 60 evidence lines, it under-harvested (Phase 3) or under-searched (Phases 1, 2 and 4).
