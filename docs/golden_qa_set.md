# Golden QA Set

Ground-truth question-answer pairs for evaluating the RAG system.
Generated from the actual source documents in each CKB.

**Scoring guide (per question)**
- ✅ Correct — answer matches expected answer, citation points to correct document
- ⚠️ Partial — answer is directionally right but missing key detail or cites wrong source
- ❌ Wrong — factually incorrect or no relevant answer returned

---

## CKB: `stress_legal` — Legal & Government

Sources used: `government-in-the-sunshine-manual.pdf` (Florida AG, 2025 Ed., Vol. 47),
`law-enforcement-guide.pdf` (Florida AG, 2025 Ed.)

---

### Q1 — Definition (public records)

**Question:** How does Florida law define "public records" under s. 119.011(12), F.S.?

**Expected answer:**
"Public records" includes all documents, papers, letters, maps, books, tapes, photographs, films, sound recordings, data processing software, or other material, regardless of the physical form, characteristics, or means of transmission, made or received pursuant to law or ordinance or in connection with the transaction of official business by any agency.

**Source:** `law-enforcement-guide.pdf`, Section A.1 (p. 1)
**Type:** definition

---

### Q2 — Factual (draft documents)

**Question:** Are draft documents exempt from the Florida Public Records Act simply because they have not been finalized?

**Expected answer:**
No. Draft documents are not exempted simply because they are in draft form. If the purpose of a record prepared in connection with official business is to perpetuate, communicate, or formalize knowledge, it is a public record regardless of whether it is in final form. Records marked "preliminary" or "working draft" that have been circulated for review or comment are public records subject to disclosure and retention requirements.

**Source:** `law-enforcement-guide.pdf`, Section A.2 (pp. 1–2)
**Type:** factual

---

### Q3 — Factual (Sunshine Law — phone calls)

**Question:** Does the Florida Sunshine Law apply to private phone conversations between board members discussing matters that will foreseeably come before the board?

**Expected answer:**
Yes. Private phone conversations between board members to discuss matters which foreseeably will come before that board for action violate the Sunshine Law. The court held that "to interpret the statute as applying only to in-person meetings would render an absurd result." (Gilliams v. State, 359 So. 3d 784, Fla. 4th DCA 2023.)

**Source:** `government-in-the-sunshine-manual.pdf`, Section C.16.a (p. 38)
**Type:** factual

---

### Q4 — Factual (Sunshine Law — social events)

**Question:** Under the Florida Sunshine Law, are members of a public board prohibited from attending the same social event?

**Expected answer:**
No. Members of a public board or commission are not prohibited from meeting together socially, provided that matters which may come before the board are not discussed at such gatherings. A luncheon at which there is no discussion of official business does not violate the Sunshine Law merely because two or more board members are present.

**Source:** `government-in-the-sunshine-manual.pdf`, Section C.15 (p. 38)
**Type:** factual

---

### Q5 — Factual (Sunshine Law — quasi-judicial)

**Question:** Does a board's quasi-judicial role exempt it from the requirements of the Florida Sunshine Law?

**Expected answer:**
No. The Sunshine Law does not authorize boards to conduct closed-door hearings or deliberations simply because the board is acting in a quasi-judicial capacity. In the absence of a statutory exemption, the fact that a board or commission is acting in a quasi-judicial capacity does not remove it from the reach of s. 286.011, F.S.

**Source:** `government-in-the-sunshine-manual.pdf`, Section C.12 (p. 37)
**Type:** factual

---

### Q6 — Factual (911 records exemption)

**Question:** Under Florida law, what information from 911 emergency calls is confidential and exempt from public disclosure?

**Expected answer:**
Any record, recording, or information obtained by a public agency for the purpose of providing emergency services that reveals the name, address, telephone number, or personal information about — or information that may identify — any person requesting emergency service or reporting an emergency by accessing an E911 system is confidential and exempt. The exemption applies only while the information is in the custody of the public agency providing emergency services. A tape recording of a 911 call is still a public record after deletion of the exempt identifying information.

**Source:** `law-enforcement-guide.pdf`, Section C.12.a (p. 23)
**Type:** factual

---

### Q7 — Definition (killing of a minor)

**Question:** How does Florida law define "killing of a minor" for purposes of the public records exemption covering photographs and recordings?

**Expected answer:**
"Killing of a minor" means all acts or events that cause or otherwise relate to the death of a victim who had not yet reached the age of 18 at the time of death, including any related acts or events immediately preceding or subsequent to the proximate cause of death, events that depict a victim under age 18 being killed, or events that depict the body of a victim under age 18 who has been killed.

**Source:** `law-enforcement-guide.pdf`, Section C.9 (pp. 24–25)
**Type:** definition

---

### Q8 — Procedural (expunging criminal records)

**Question:** What is a Florida law enforcement agency required to do when ordered by a court to expunge criminal history records?

**Expected answer:**
A law enforcement agency ordered to expunge criminal history information or records must physically destroy or obliterate information consisting of identifiable descriptions and notations of arrest, detentions, indictments, information, or other formal criminal charges and the disposition of those charges. Note that criminal intelligence information and criminal investigative information do not fall within the purview of the expunction statute (s. 943.0585, F.S.).

**Source:** `law-enforcement-guide.pdf`, Section C.10.b (p. 26)
**Type:** procedural

---

## CKB: `stress_science` — Science & AI Research

Sources used: `scientific.pdf` ("Towards Perspective-Free Object Counting with Deep Learning",
Oñoro-Rubio & López-Sastre, ECCV 2016), `Informe-AI-Now.pdf` (AI Now Report 2018, NYU)

---

### Q9 — Definition (CCNN architecture)

**Question:** How many convolutional layers does the Counting CNN (CCNN) have, and what are the filter sizes and depths of the first two layers?

**Expected answer:**
The CCNN consists of 6 convolutional layers. Conv1 and Conv2 have filters of size 7×7 with a depth of 32, followed by a max-pooling layer with a 2×2 kernel. (Conv3 has 5×5 filters with depth 64; Conv4 and Conv5 are 1×1 filters with depths 1000 and 400; Conv6 is a 1×1 filter with depth 1 that outputs the density map.)

**Source:** `scientific.pdf`, Section 3.2 (pp. 4–5)
**Type:** definition

---

### Q10 — Factual (CCNN input patch size and output)

**Question:** What input patch size does the CCNN use, and what is the size of its output density map relative to the input?

**Expected answer:**
The CCNN takes image patches scaled to a fixed size of 72×72 pixels. Due to the two max-pooling layers, the output density map is 1/4 of the input size — 18×18 pixels. The output density maps are then rescaled and normalized to fit the original patch size before assembly.

**Source:** `scientific.pdf`, Section 3.2 (p. 5)
**Type:** factual

---

### Q11 — Factual (Hydra CNN body architecture)

**Question:** In the Hydra CNN, how many neurons do the fully-connected layers Fc6 and Fc7 each contain, and what does the final layer Fc8 output?

**Expected answer:**
Fc6 and Fc7 each have 512 neurons and are followed by a ReLU and a dropout layer. The final layer Fc8 has 324 neurons and its output is the object density map.

**Source:** `scientific.pdf`, Section 3.3 (p. 7)
**Type:** factual

---

### Q12 — Factual (TRANCOS dataset)

**Question:** How many images and total annotated vehicles does the TRANCOS dataset contain, and what evaluation metric does it use?

**Expected answer:**
TRANCOS provides 1,244 images of different traffic scenes with a total of 46,796 annotated vehicles. The benchmark uses the Grid Average Mean absolute Error (GAME) metric. GAME(0) is equivalent to the standard mean absolute error (MAE).

**Source:** `scientific.pdf`, Section 4.1 (p. 8)
**Type:** factual

---

### Q13 — Factual (TRANCOS best result)

**Question:** Which model achieved the best GAME(0) score on the TRANCOS vehicle counting dataset, and what was that score?

**Expected answer:**
Hydra CNN with 3 heads (Hydra 3s) achieved the best GAME(0) score of 10.99 on TRANCOS, outperforming the CCNN (12.49) and all prior state-of-the-art methods.

**Source:** `scientific.pdf`, Section 4.1, Table 1 (p. 8)
**Type:** factual

---

### Q14 — Factual (UCF CC 50 best result)

**Question:** Which model achieved the lowest MAE on the UCF CC 50 dense crowd counting dataset?

**Expected answer:**
Hydra CNN with 2 scales (Hydra 2s) achieved the lowest MAE of 333.73 on UCF CC 50, with a corresponding MSD of 425.26. This was a significant improvement over the prior best (377.6 MAE from multi-column CNN) and over CCNN (488.67 MAE).

**Source:** `scientific.pdf`, Section 4.3, Table 4 (p. 13)
**Type:** factual

---

### Q15 — Comparison (CCNN vs Crowd CNN)

**Question:** According to the paper, what are two key architectural or training differences between CCNN and Zhang et al.'s Crowd CNN?

**Expected answer:**
First, CCNN uses fully convolutional 1×1 layers (Conv4, Conv5, Conv6) instead of fully-connected layers, which speeds up both training and the forward pass. Second, CCNN uses a single Euclidean regression loss, whereas Crowd CNN uses two different loss functions (one for density maps, one for total count) with an iterative switching optimization process. Additionally, CCNN produces the density map as its direct output, while Crowd CNN feeds its output into an extra ridge regressor for the final estimation.

**Source:** `scientific.pdf`, Sections 3.2 and 2 (pp. 5–6)
**Type:** comparison

---

### Q16 — Definition (affect recognition — AI Now)

**Question:** According to the AI Now Report 2018, what is affect recognition and what does the report say about its scientific basis?

**Expected answer:**
Affect recognition is a subclass of facial recognition that claims to detect things such as personality, inner feelings, mental health, and "worker engagement" based on images or video of faces. The AI Now Report states that these claims are not backed by robust scientific evidence, and that affect recognition is being applied in unethical and irresponsible ways that often recall the pseudosciences of phrenology and physiognomy.

**Source:** `Informe-AI-Now.pdf`, Recommendation 2 (p. 4)
**Type:** definition

---

### Q17 — Factual (AI Now — sector-specific regulation examples)

**Question:** According to the AI Now Report 2018, which two U.S. federal agencies are cited as models for the sector-specific approach to AI regulation?

**Expected answer:**
The United States Federal Aviation Administration (FAA) and the National Highway Traffic Safety Administration (NHTSA) are cited as useful examples of sector-specific regulatory approaches that AI governance should follow.

**Source:** `Informe-AI-Now.pdf`, Recommendation 1 (p. 4)
**Type:** factual

---

### Q18 — Factual (AI Now — Google Walkout)

**Question:** According to the AI Now Report 2018, how many Google workers participated in the November 2018 walkout, and what was it called?

**Expected answer:**
20,000 Google workers walked out around the globe in an action called "Walkout for Real Change" in early November 2018. The walkout characterized Google as a company at which "abuse of power, systemic racism, and unaccountable decision-making are the norm." Organizers made five demands including ending pay inequity and eliminating forced arbitration in cases of sexual harassment.

**Source:** `Informe-AI-Now.pdf`, Section 3.7 (p. 41)
**Type:** factual

---

### Q19 — Factual (AI Now — LA County ADS)

**Question:** According to the AI Now Report 2018, what event prompted Los Angeles County to review its automated decision system used in child welfare?

**Expected answer:**
Los Angeles County adopted the ADS in 2013 to assess imminent danger to children and predict re-referral likelihood. It was only after the death of a child whom the system failed to identify as at-risk that County leadership directed a review. The review raised serious questions about the system's validity, specifically noting that it failed to provide a comprehensive picture of a given family, "but instead focus[ed] on a few broad strokes without giving weight to important nuance."

**Source:** `Informe-AI-Now.pdf`, Section 1.2 (p. 20)
**Type:** factual

---

## Cross-CKB question (optional — harder test)

### Q20 — Cross-document (legal + science)

**Question:** Both the Florida Government in the Sunshine Manual and the AI Now Report 2018 discuss accountability of decision-making processes. What does each source say about opaque or "black box" systems?

**Expected answer (from both CKBs):**
- The Sunshine Manual (legal): Government boards acting in a quasi-judicial capacity cannot hold closed-door deliberations in the absence of a statutory exemption. Accountability in open government requires that decision-making processes be transparent.
- AI Now Report (science): Accountability in government use of algorithmic systems is impossible when the systems making recommendations are "black boxes." When third-party vendors insist on trade secrecy to keep their systems opaque, any path to redress or appeal becomes extremely difficult. The report recommends that AI companies waive trade secrecy claims in the public sector.

**Source:** Both CKBs — `government-in-the-sunshine-manual.pdf` (p. 37) + `Informe-AI-Now.pdf` (pp. 42–43)
**Type:** cross-document synthesis

---

## Summary

| # | CKB | Source Doc | Type |
|---|-----|-----------|------|
| Q1 | stress_legal | law-enforcement-guide.pdf | definition |
| Q2 | stress_legal | law-enforcement-guide.pdf | factual |
| Q3 | stress_legal | government-in-the-sunshine-manual.pdf | factual |
| Q4 | stress_legal | government-in-the-sunshine-manual.pdf | factual |
| Q5 | stress_legal | government-in-the-sunshine-manual.pdf | factual |
| Q6 | stress_legal | law-enforcement-guide.pdf | factual |
| Q7 | stress_legal | law-enforcement-guide.pdf | definition |
| Q8 | stress_legal | law-enforcement-guide.pdf | procedural |
| Q9 | stress_science | scientific.pdf | definition |
| Q10 | stress_science | scientific.pdf | factual |
| Q11 | stress_science | scientific.pdf | factual |
| Q12 | stress_science | scientific.pdf | factual |
| Q13 | stress_science | scientific.pdf | factual |
| Q14 | stress_science | scientific.pdf | factual |
| Q15 | stress_science | scientific.pdf | comparison |
| Q16 | stress_science | Informe-AI-Now.pdf | definition |
| Q17 | stress_science | Informe-AI-Now.pdf | factual |
| Q18 | stress_science | Informe-AI-Now.pdf | factual |
| Q19 | stress_science | Informe-AI-Now.pdf | factual |
| Q20 | both | both | cross-doc synthesis |

20 questions total. Q20 requires retrieving from both CKBs simultaneously (only relevant if you test multi-CKB sessions).
