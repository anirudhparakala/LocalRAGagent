# Graph Expansion Test Candidates

Adjacent chunk pairs where the target has significant content not in the seed.
**How to read**: If you can write a question whose answer is *only* in the TARGET chunk,
that question would fail without graph expansion (retrieval would return the seed chunk
but not the target, since the target has no strong query signal of its own).

**Key signal to look for in edge counts**: `explicit` edges = cross-reference links
extracted from document text (e.g. 'see IAS 36 paragraph 10'). If this is 0, the
ingest pipeline did not extract cross-doc links — only adjacent/parent edges exist.

---

## eval_accounting

**Chunks:** 195 active  |  **Docs:** 2

**Edge counts by type:**

- `parent`: 190
- `adjacent`: 60
- `references`: 8
- `defines`: 2

**Adjacent pairs analyzed:** 57

**Top candidates** — read each pair and ask: could you write a question whose
answer is ONLY in the target? That is a graph expansion test question.

### eval_accounting Pair 1 · score=66.7

**SEED** (`table` · `...2ad3da83aad_001_0094`):
> | 112 | An intangible asset shall be derecognised: | | --- | --- | | (a) on disposal; or |  | | (b) when no future economic benefts are expected from its use or |  | | disposal. |  | | 113 | The gain or loss arising from the derecognition of an intangible asset shall | | be determined as the difference between the net disposal proceeds, if any, |

**TARGET** (`table` · `...2ad3da83aad_001_0095`):
> | 129 | [Deleted] | | --- | --- | | 130 | An entity shall apply this Standard: | | (a) to the accounting for intangible assets acquired in business |  | | combinations for which the agreement date is on or after 31 March |  | | 2004; and |  | | (b) to the accounting for all other intangible assets prospectively from the |  | | beginning of the first annual period beginning on or after 31 March |  | | 2004. Thus, the entity shall not adjust the carrying amount of |  | | intangible assets recognis

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

### eval_accounting Pair 2 · score=42.5

**SEED** (`clause` · `...2ad3da83aad_001_0025`):
> (c) administration and other general overhead costs.

**TARGET** (`paragraph` · `...2ad3da83aad_001_0026`):
> 25  Normally, the price an entity pays to acquire separately an intangible asset will reflect expectations about the probability that the expected future economic benefits embodied in the asset will flow to the entity. In other words, the entity expects there to be an inflow of economic benefits, even if there is uncertainty about the timing or the amount of the inflow. Therefore, the probability recognition criterion in paragraph 21(a) is always considered to be satisfied for separately acquire

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

### eval_accounting Pair 3 · score=42.3

**SEED** (`clause` · `...2ad3da83aad_001_0061`):
> (h) whether the useful life of the asset is dependent on the useful life of other assets of the entity.

**TARGET** (`paragraph` · `...2ad3da83aad_001_0062`):
> 89  The accounting for an intangible asset is based on its useful life. An intangible asset with a finite useful life is amortised (see paragraphs 97–106), and an intangible asset with an indefinite useful life is not (see paragraphs 107–110). The Illustrative Examples accompanying this Standard illustrate the determination of useful life for different intangible assets, and the subsequent accounting for those assets based on the useful life determinations.  90  Many factors are considered in de

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

### eval_accounting Pair 4 · score=40.3

**SEED** (`clause` · `...2ad3da83aad_001_0045`):
> (c) expenditure on training staff to operate the asset.

**TARGET** (`paragraph` · `...2ad3da83aad_001_0046`):
> 65  The cost of an internally generated intangible asset for the purpose of paragraph 24 is the sum of expenditure incurred from the date when the intangible asset first meets the recognition criteria in paragraphs 21, 22 and 57. Paragraph 71 prohibits reinstatement of expenditure previously recognised as an expense.  66  The cost of an internally generated intangible asset comprises all directly attributable costs necessary to create, produce, and prepare the asset to be capable of operating in

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

### eval_accounting Pair 5 · score=37.3

**SEED** (`clause` · `...bdfbaadb2e3_001_0013`):
> (c) a significant decline in budgeted net cash flows or operating profit, or a significant increase in budgeted loss, flowing from the asset; or (d) operating losses or net cash outflows for the asset, when current period amounts are aggregated with budgeted amounts for the future.

**TARGET** (`paragraph` · `...bdfbaadb2e3_001_0015`):
> 13  The list in paragraph 12 is not exhaustive. An entity may identify other indications that an asset may be impaired and these would also require the entity to determine the asset’s recoverable amount or, in the case of goodwill, perform an impairment test in accordance with paragraphs 80–99.  2 Once an asset meets the criteria to be classified as held for sale (or is included in a disposal group that is classified as held for sale), it is excluded from the scope of this Standard and is accoun

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

### eval_accounting Pair 6 · score=36.1

**SEED** (`clause` · `...2ad3da83aad_001_0078`):
> (e) copyrights, patents and other industrial property rights, service and operating rights; (c) residual values.

**TARGET** (`paragraph` · `...2ad3da83aad_001_0080`):
> 119  A class of intangible assets is a grouping of assets of a similar nature and use in an entity’s operations. Examples of separate classes may include:  (a) brand names;  (b) mastheads and publishing titles;  © IFRS Foundation A1543  IAS 38  (f) recipes, formulae, models, designs and prototypes; and  (g) intangible assets under development.  The classes mentioned above are disaggregated (aggregated) into smaller (larger) classes if this results in more relevant information for the users of th

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

### eval_accounting Pair 7 · score=35.2

**SEED** (`clause` · `...2ad3da83aad_001_0033`):
> (c) the difference in (a) or (b) is significant relative to the fair value of the assets exchanged.

**TARGET** (`paragraph` · `...2ad3da83aad_001_0034`):
> 45  One or more intangible assets may be acquired in exchange for a non-monetary asset or assets, or a combination of monetary and non-monetary assets. The following discussion refers simply to an exchange of one non-monetary asset for another, but it also applies to all exchanges described in the preceding sentence. The cost of such an intangible asset is measured at fair value unless (a) the exchange transaction lacks commercial substance or (b) the fair value of neither the asset received nor

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

### eval_accounting Pair 8 · score=34.9

**SEED** (`clause` · `...bdfbaadb2e3_001_0100`):
> (c) other market borrowing rates.

**TARGET** (`paragraph` · `...bdfbaadb2e3_001_0101`):
> A15  Whichever approach an entity adopts for measuring the value in use of an asset, interest rates used to discount cash flows should not reflect risks for which the estimated cash flows have been adjusted. Otherwise, the effect of some assumptions will be double-counted.  © IFRS Foundation A1485  IAS 36  A16  When an asset-specific rate is not directly available from the market, an entity uses surrogates to estimate the discount rate. The purpose is to estimate, as far as possible, a market as

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

## eval_privacy_law

**Chunks:** 1607 active  |  **Docs:** 2

**Edge counts by type:**

- `adjacent`: 1188
- `parent`: 694
- `references`: 184
- `defines`: 121

**Adjacent pairs analyzed:** 863

**Top candidates** — read each pair and ask: could you write a question whose
answer is ONLY in the target? That is a graph expansion test question.

### eval_privacy_law Pair 1 · score=101.2

**SEED** (`clause` · `...baa4f8b6bc0_001_0074`):
> (52) As regards stand-alone AI systems, namely high-risk AI systems other than those that are safety components of products, or that are themselves products, it is appropriate to classify them as high-risk if, in light of their intended purpose, they pose a high risk of harm to the health and safety or the fundamental rights of persons, taking into

**TARGET** (`clause` · `...baa4f8b6bc0_001_0075`):
> (53) It is also important to clarify that there may be specific cases in which AI systems referred to in pre-defined areas specified in this Regulation do not lead to a significant risk of harm to the legal interests protected under those areas because they do not materially influence the decision-making or do not harm those interests substantially. For the purposes of this Regulation, an AI system that does not materially influence the outcome of decision-making should be understood to be an AI

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

### eval_privacy_law Pair 2 · score=93.1

**SEED** (`clause` · `...baa4f8b6bc0_001_0068`):
> (48) The extent of the adverse impact caused by the AI system on the fundamental rights protected by the Charter is of particular relevance when classifying an AI system as high risk. Those rights include the right to human dignity, respect for private and family life, protection of personal data, freedom of expression and information, freedom of a

**TARGET** (`clause` · `...baa4f8b6bc0_001_0069`):
> (49) As regards high-risk AI systems that are safety components of products or systems, or which are themselves products or systems falling within the scope of Regulation (EC) No 300/2008 of the European Parliament and of the Council (24), Regulation (EU) No 167/2013 of the European Parliament and of the Council (25), Regulation (EU) No 168/2013 of the European Parliament and of the Council (26), Directive 2014/90/EU of the European Parliament and of the Council (27), Directive (EU) 2016/797 of

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

### eval_privacy_law Pair 3 · score=84.3

**SEED** (`clause` · `...baa4f8b6bc0_001_1023`):
> (5) in Article 57, the following subparagraph is added:

**TARGET** (`paragraph` · `...baa4f8b6bc0_001_1024`):
> Regulation (EU) 2018/1139 is amended as follows:  ‘3. Without prejudice to paragraph 2, when adopting implementing acts pursuant to paragraph 1 concerning Artificial Intelligence systems which are safety components within the meaning of Regulation (EU) 2024/1689 of the European Parliament and of the Council (*), the requirements set out in Chapter III, Section 2, of that Regulation shall be taken into account.  (*) Regulation (EU) 2024/1689 of the European Parliament and of the Council of 13 Jun

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

### eval_privacy_law Pair 4 · score=75.3

**SEED** (`clause` · `...baa4f8b6bc0_001_0063`):
> (45) Practices that are prohibited by Union law, including data protection law, non-discrimination law, consumer protection law, and competition law, should not be affected by this Regulation.

**TARGET** (`clause` · `...baa4f8b6bc0_001_0064`):
> (46) High-risk AI systems should only be placed on the Union market, put into service or used if they comply with certain mandatory requirements. Those requirements should ensure that high-risk AI systems available in the Union or whose output is otherwise used in the Union do not pose unacceptable risks to important Union public interests as recognised and protected by Union law. On the basis of the New Legislative Framework, as clarified in the Commission notice ‘The “Blue Guide” on the implem

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

### eval_privacy_law Pair 5 · score=69.8

**SEED** (`clause` · `...baa4f8b6bc0_001_0013`):
> (10) The fundamental right to the protection of personal data is safeguarded in particular by Regulations (EU) 2016/679 (11) and (EU) 2018/1725 (12) of the European Parliament and of the Council and Directive (EU) 2016/680 of the European Parliament and of the Council (13). Directive 2002/58/EC of the European Parliament and of the Council (14) add

**TARGET** (`clause` · `...baa4f8b6bc0_001_0014`):
> (7) Regulation (EC) No 765/2008 of the European Parliament and of the Council of 9 July 2008 setting out the requirements for accreditation and repealing Regulation (EEC) No 339/93 (OJ L 218, 13.8.2008, p. 30). (8) Decision No 768/2008/EC of the European Parliament and of the Council of 9 July 2008 on a common framework for the marketing of products, and repealing Council Decision 93/465/EEC (OJ L 218, 13.8.2008, p. 82). (9) Regulation (EU) 2019/1020 of the European Parliament and of the Council

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

### eval_privacy_law Pair 6 · score=65.5

**SEED** (`clause` · `...baa4f8b6bc0_001_0168`):
> (120) Furthermore, obligations placed on providers and deployers of certain AI systems in this Regulation to enable the detection and disclosure that the outputs of those systems are artificially generated or manipulated are particularly relevant to facilitate the effective implementation of Regulation (EU) 2022/2065. This applies in particular as

**TARGET** (`clause` · `...baa4f8b6bc0_001_0169`):
> (121) Standardisation should play a key role to provide technical solutions to providers to ensure compliance with this Regulation, in line with the state of the art, to promote innovation as well as competitiveness and growth in the single market. Compliance with harmonised standards as defined in Article 2, point (1)(c), of Regulation (EU) No 1025/2012 of the European Parliament and of the Council (41), which are normally expected to reflect the state of the art, should be a means for provider

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

### eval_privacy_law Pair 7 · score=58.6

**SEED** (`clause` · `...baa4f8b6bc0_001_0221`):
> (160) The market surveillance authorities and the Commission should be able to propose joint activities, including joint investigations, to be conducted by market surveillance authorities or market surveillance authorities jointly with the Commission, that have the aim of promoting compliance, identifying non-compliance, raising awareness and provi

**TARGET** (`clause` · `...baa4f8b6bc0_001_0222`):
> (161) It is necessary to clarify the responsibilities and competences at Union and national level as regards AI systems that are built on general-purpose AI models. To avoid overlapping competences, where an AI system is based on a general-purpose AI model and the model and system are provided by the same provider, the supervision should (49) Directive 2013/36/EU of the European Parliament and of the Council of 26 June 2013 on access to the activity of credit institutions and the prudential supe

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

### eval_privacy_law Pair 8 · score=52.6

**SEED** (`clause` · `...baa4f8b6bc0_001_0216`):
> (157) This Regulation is without prejudice to the competences, tasks, powers and independence of relevant national public authorities or bodies which supervise the application of Union law protecting fundamental rights, including equality bodies and data protection authorities. Where necessary for their mandate, those national public authorities or

**TARGET** (`clause` · `...baa4f8b6bc0_001_0217`):
> (158) Union financial services law includes internal governance and risk-management rules and requirements which are applicable to regulated financial institutions in the course of provision of those services, including when they make use of AI systems. In order to ensure coherent application and enforcement of the obligations under this Regulation and relevant rules and requirements of the Union financial services legal acts, the competent authorities for the supervision and enforcement of thos

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

## eval_govt_finance

**Chunks:** 841 active  |  **Docs:** 1

**Edge counts by type:**

- `parent`: 592
- `adjacent`: 479
- `references`: 458
- `defines`: 7

**Adjacent pairs analyzed:** 476

**Top candidates** — read each pair and ask: could you write a question whose
answer is ONLY in the target? That is a graph expansion test question.

### eval_govt_finance Pair 1 · score=180.1

**SEED** (`paragraph` · `...7a939b6b50b_001_0156`):
> Total 8,071.4 752.2 7,319.2 18.6 7,337.8  The accompanying notes are an integral part of these financial statements.  FY 2025 FINANCIAL STATEMENTS 60

**TARGET** (`paragraph` · `...7a939b6b50b_001_0157`):
> Department of Health and Human Services 1,907.3 170.1 1,737.2 1.0 1,738.2 Social Security Administration 1,530.5 0.3 1,530.2 - 1,530.2 Department of Defense 1,049.0 67.3 981.7 236.7 1,218.4 Interest on Treasury Securities held by the public 909.1 - 909.1 - 909.1 Department of Veterans Affairs 515.6 5.9 509.7 (37.7) 472.0 Department of the Treasury 321.5 99.2 222.3 - 222.3 Department of Agriculture 213.7 10.6 203.1 - 203.1 Department of Transportation 116.8 1.5 115.3 - 115.3 Department of Homelan

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

### eval_govt_finance Pair 2 · score=127.8

**SEED** (`table` · `...7a939b6b50b_001_0842`):
> | (In billions of dollars) | Funds other than those from Dedicated Collections | Funds from Dedicated Collections (Note 22) | Eliminations | Total | | --- | --- | --- | --- | --- | | 2024 |  |  |  |  | | Revenue (Note 19): Individual income tax and tax withholdings Corporate income taxes *Customs duties Excise taxes Unemployment taxes Estate and gi

**TARGET** (`table` · `...7a939b6b50b_001_0843`):
> | (In trillions of dollars) | 2025 | 2024 | 2023 | 2022 | 2021 | | --- | --- | --- | --- | --- | --- | | Federal Old-Age, Survivors and Disability Insurance (Social Security):11 _Revenue (contributions and dedicated taxes) from:_ Participants who have attained eligibility age (age 62 and over) Participants who have not attained eligibility age Future participants All current and future participants _Expenditures for scheduled future benefits for:_ Participants who have attained eligibility age (

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

### eval_govt_finance Pair 3 · score=93.5

**SEED** (`clause` · `...7a939b6b50b_001_0342`):
> 48.1 (0.9) 571.0 (8.2) 610.0 0.7 610.7

**TARGET** (`paragraph` · `...7a939b6b50b_001_0343`):
> Net position, beginning of period 2,475.8 148.4 587.2 496.5 3,707.9 (0.6) 3,707.3  Adjustments to beginning net position  Beginning net position,  adjusted 2,475.8 148.4 587.2 496.5 3,707.9 (0.6) 3,707.3  Individual income taxes and tax withholdings 1,118.2 189.9 415.9 0.1 1,724.1 - 1,724.1  Other taxes and miscellaneous earned revenue  - - 0.4 143.4 143.8 - 143.8  Other changes in fund balance (e.g., appropriations, transfers)  Federal non-exchange revenue 62.5 6.8 - 43.5 112.8 - 112.8  Total f

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

### eval_govt_finance Pair 4 · score=91.3

**SEED** (`clause` · `...7a939b6b50b_001_0347`):
> 43.0 (1.8) 493.0 (1.8) 532.4 (0.2) 532.2

**TARGET** (`paragraph` · `...7a939b6b50b_001_0348`):
> Adjustments to beginning net position  Changes in accounting principles - - - (0.1) (0.1) - (0.1)  Beginning net position,  adjusted 2,574.2 116.1 575.4 494.7 3,760.4 - 3,760.4  Individual income taxes and tax withholdings 1,096.9 186.3 394.7 0.1 1,678.0 - 1,678.0  Other taxes and miscellaneous earned revenue  - - 0.3 130.2 130.5 - 130.5  Other changes in fund balance (e.g., appropriations, transfers)  Federal non-exchange revenue 63.7 5.0 10.6 43.4 122.7 (0.2) 122.5  Total financing sources 1,2

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

### eval_govt_finance Pair 5 · score=85.8

**SEED** (`table_row` · `...7a939b6b50b_001_0650`):
> [Table 30, continued] | Col_0 | Col_1 | Col_2 | Col_3 | Col_4 | Col_5 | Col_6 | Col_7 | Col_8 | Col_9 | Col_10 | Col_11 | Col_12 | Col_13 | Col_14 | Col_15 | Col_16 | Col_17 | Col_18 | Col_19 | | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | |  |  |  |  |  |  |  |  |  |  |  |

**TARGET** (`table` · `...7a939b6b50b_001_0651`):
> | Col_0 | Col_1 | Col_2 | Col_3 | Col_4 | Col_5 | Col_6 | Col_7 | Col_8 | Col_9 | Col_10 | Col_11 | Col_12 | Col_13 | Col_14 | Col_15 | | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | | Change in Veterans Compensation and Burial Benefits as of September 30, 2025, and 2024 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | |  |  |  | Compensation |  |

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

### eval_govt_finance Pair 6 · score=81.1

**SEED** (`table_row` · `...7a939b6b50b_001_0821`):
> [Table 55, continued] | Col_0 | Col_1 | Col_2 | Col_3 | Col_4 | Col_5 | Col_6 | Col_7 | Col_8 | Col_9 | Col_10 | Col_11 | Col_12 | | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | |  |  |  |  |  |  |  |  |  |  |  |  |  |

**TARGET** (`table` · `...7a939b6b50b_001_0822`):
> | Col_0 | Col_1 | Col_2 | Col_3 | Col_4 | Col_5 | Col_6 | Col_7 | Col_8 | | --- | --- | --- | --- | --- | --- | --- | --- | --- | |  |  |  |  |  |  |  |  |  | | Revenues and Expenditures for Medicare and Social Security Trust Funds and the Total Federal |  |  |  |  |  |  |  |  | | Budget for the Fiscal Year Ended September 30, 2025 |  |  |  |  |  |  |  |  | |  |  |  |  |  |  |  |  |  | |  |  | Trust Funds |  |  |  |  |  |  | | (In billions of dollars) |  | HI | SMI |  | OASDI | Total | All Other

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

### eval_govt_finance Pair 7 · score=79.3

**SEED** (`table` · `...7a939b6b50b_001_0832`):
> | Col_0 | Col_1 | Col_2 | Col_3 | Col_4 | Col_5 | Col_6 | | --- | --- | --- | --- | --- | --- | --- | |  |  |  |  |  |  |  | | Estimated Acreage by Predominant Use as of September 30, 2025, and 2024 |  |  |  |  |  |  | |  |  |  |  |  |  |  | |  | Property, |  |  | Property, |  |  | |  | Plant, & |  |  | Plant, & |  |  | |  | Equipment | Stewardship

**TARGET** (`table` · `...7a939b6b50b_001_0833`):
> | Col_0 | Col_1 | Col_2 | Col_3 | Col_4 | Col_5 | Col_6 | | --- | --- | --- | --- | --- | --- | --- | |  |  |  |  |  |  |  | | Individual Income Tax Liability for Tax Year 2022 |  |  |  |  |  |  | |  |  |  |  |  |  |  | |  |  |  |  | Average | Average |  | |  |  |  | Total | Adjusted | Income | Income | |  | Number of | Adjusted | Income | Gross Income | Tax per | Tax as a | |  | Taxable | Gross Income | Tax | per Return | Return | Percentage | |  | Returns | (In millions | (In millions | (In wh

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

### eval_govt_finance Pair 8 · score=72.7

**SEED** (`table` · `...7a939b6b50b_001_0624`):
> | Col_0 | Col_1 | Col_2 | Col_3 | Col_4 | Col_5 | Col_6 | Col_7 | | --- | --- | --- | --- | --- | --- | --- | --- | |  |  |  |  |  |  |  |  | | Investments in GSEs as of September 30, 2024 |  |  |  |  |  |  |  | |  |  |  |  |  |  |  |  | |  |  |  |  |  | Cumulative |  |  | |  |  |  | Gross |  | Valuation |  | Fair | | (In billions of dollars) |  |

**TARGET** (`table` · `...7a939b6b50b_001_0625`):
> | Col_0 | Col_1 | Col_2 | Col_3 | Col_4 | Col_5 | Col_6 | Col_7 | | --- | --- | --- | --- | --- | --- | --- | --- | |  |  |  |  |  |  |  |  | | Investments as of September 30, 2025 |  |  |  |  |  |  |  | |  |  |  |  |  |  |  |  | | (In billions of dollars) |  |  | Level 1 | Level 2 | Level 3 | Other | Total | |  |  |  |  |  |  |  |  | | Pension Benefit Guaranty Corporation: |  |  |  |  |  |  |  | |  | Equity securities |  | 5.1 | 12.5 | - | - | 17.6 | |  | Corporate bonds and other |  | - | 14.2

_Candidate question (fill in after reading):_ \_\_\_\_\_

---

