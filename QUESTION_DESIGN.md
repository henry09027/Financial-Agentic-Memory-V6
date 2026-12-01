# How the benchmark questions are designed

This document explains how `generate_edgar_benchmark.py` and `generate_broker_benchmark.py`
turn raw financial records into evidence-retrieval questions. It covers:

* the task and why it is framed as retrieval;
* the design principles shared by both domains;
* every question template, with its parameters, gold rule and rejection rules;
* how each context (the evidence list a model sees) is built and checked;
* the quality controls, and the biases you should keep in mind when analysing results.

Every question text quoted here was rendered by the real template functions. The tickers,
firms, accessions and dates in them are illustrative.

---

## 1. The task

Each example gives a retrieval method two things: a **question**, and an **evidence list** of
structured records: its natural neighbourhood (section 2.5), at least the gold records plus one
distractor and at most 60 records (`--max-context-size`). The method must return the IDs of exactly the records needed to
answer the question:

```
input : question + evidence_list            (pipeline_common.retriever_payload)
output: ["e_3f1c0a9b2d4e", "e_9a77c2d01f3b", ...]
score : exact_match = (set(output) == set(golden_evidence_ids))
```

The method never writes the numerical answer itself. There are three reasons for this.

**First, scoring is unambiguous.** Each question has one correct set of evidence IDs, fixed
by a deterministic rule. Nothing depends on parsing free-text answers, rounding or units.

**Second, it isolates the memory and retrieval problem.** The experiment asks whether a
knowledge graph or a semantic layer helps a model find the right facts among confusable
neighbours. Getting the right facts is necessary for any correct downstream answer. Asking
for the facts directly avoids mixing retrieval errors with arithmetic errors.

**Third, the answer is still recorded.** Every example stores a `private_answer`: the value,
change, direction or winner that the gold evidence implies. It is never shown to a model and
is not used in scoring. It is there for error analysis, or for a later answer-generation
benchmark.

---

## 2. Shared design principles

### 2.1 Each question fully specifies its selection rule

Natural financial questions are ambiguous. "Latest" could mean most recently filed or most
recent period. "The change" leaves open which two observations to use. The phrase "at least
10%" has to be pinned down to a formula.

Every template states the rule explicitly, so a careful reader could select the gold
evidence by hand. Each template spells out:

* which entity, metric and period;
* which date field orders the records (`filed` for EDGAR, `date` for broker);
* whether date bounds are inclusive;
* the exact arithmetic (for example `100 * abs(new-old)/abs(old)`);
* how many records to return, and that supporting records must be returned even when the
  conclusion is "unchanged" or names only one winner.

This makes the benchmark a test of retrieval and of following instructions over structured
evidence. It does not test guessing the intent behind a vague question.

### 2.2 Every question has a cutoff

Every example has a `cutoff` date. Every question ends with the same sentence:

> Cutoff: YYYY-MM-DD, inclusive; ignore later evidence.

The cutoff simulates asking the question at a point in time. The generator applies it
twice:

1. Gold is resolved only from records dated on or before the cutoff.
2. The evidence list never contains a record dated after the cutoff.

Stating the cutoff inside the question means the retrieval method needs nothing beyond the
question text and the evidence list (see `RETRIEVER_CONTRACT` in `pipeline_common.py`).

### 2.3 Ties are rejected, not broken

Whenever a rule selects "the latest", "the earliest" or "exactly one" record, two candidates
on the same date make the question ambiguous. The generator does not break such ties by
filing order or ID. It **rejects the candidate question**, and records the reason as
`ambiguous_endpoint` (EDGAR) or `ambiguous_same_day` (broker). Every published question
therefore has exactly one correct answer.

### 2.4 A five-level difficulty ladder

Both domains use the same five levels. Each level adds a reasoning operation that a
retrieval method must perform correctly.

| Level | Operation | What the method must do | Gold size |
|---|---|---|---|
| L1 | Lookup | Match one record by exact identifying attributes | 1 |
| L2 | Filter with arithmetic | Scan a date range and keep every record passing a computed threshold | variable (≥ 1) |
| L3 | Latest per group | For two groups, pick the most recent record of each as of the cutoff | 2 |
| L4 | Two-endpoint temporal change | Pick the two records on either side of a boundary, or at the ends of a window | 2 |
| L5 | Multi-entity or multi-version comparison | Pick two endpoints for each of two groups, or two filing versions each containing two periods | 4 |

The level is not a perfect difficulty measure. An L2 question with one qualifying report can
be easier than a crowded L1 lookup. But each step up adds a selection rule that L1 does not
need.

### 2.5 Contexts are natural neighbourhoods, never padded

The evidence list is **not** gold plus random noise. It is a *natural neighbourhood*: all
eligible records of the same entity (and metric family, for EDGAR) dated within `r` days of
any gold record and on or before the cutoff. The radius `r` comes from
`0, 7, 14, 30, 60, 90, 180, 365, 730` days.

This has three consequences.

* **Distractors are hard negatives.** They come from the same company and the same time
  window: other filing versions of the same period, other periods reported in the same
  filing, other firms' reports on the same day. A method cannot win by matching surface
  features.
* **Context size is an outcome, not a choice.** Every distinct neighbourhood that passes the
  checks below is kept, whatever its size, up to `--max-context-size` records (default 60).
  A larger neighbourhood is rejected (`context_too_large`), never trimmed, because trimming
  would break the "natural neighbourhood" property. There is no list of allowed sizes, and the
  generator never pads a neighbourhood.
* **One question gets several context variants.** The same base question appears once per
  distinct neighbourhood, from different radii (a radius whose neighbourhood equals that of a
  smaller radius adds nothing). The contexts nest: the larger context contains the smaller one. This allows controlled comparisons of how performance changes as context
  grows. All variants share one `base_id`.

### 2.6 The context must be sufficient on its own

A neighbourhood is accepted only if resolving the question **from the context alone** gives
exactly the same gold set and the same private answer as resolving it from the full
history.

This matters for rules that depend on adjacency. Suppose an L2 question looks for
consecutive filings whose values differ by at least 5%. Now suppose a context omits an
intermediate filing version. In that context, two non-consecutive filings would look
consecutive and could create a false qualifying revision. Such contexts are rejected with
reason `context_gold_mismatch`. Every published context is therefore self-consistent: a
perfect reader of the context reaches the official gold.

### 2.7 Two independent gold implementations

Each domain computes gold twice, with separately written code:

1. **The resolver.** `resolve` (EDGAR) or `resolve_gold` (broker) is procedural code that
   selects gold directly.
2. **The contract evaluator.** `evaluate_contract` (EDGAR) or `evaluate_golden_conditions`
   (broker) interprets the structured `golden_conditions` contract stored in the example.

A candidate is kept only if both implementations agree, both on the full history and on
every context variant. Publication repeats the check for every example. The broker contract
is fully declarative: predicate branches with a selection mode. It also stores an SQL-like
rendering in `diagnostics.golden_conditions_sql_like`. This rendering documents the rule
and is never executed.

### 2.8 Deduplication on the "effective question"

Proposals often produce questions that differ only in their cutoff but have the same
answer. For example, "the latest targets as of 2024-06-30" and "as of 2024-07-15" are the
same question if no new reports appeared in between. The generator rejects a candidate when
its template, its parameters (excluding the cutoff) and its gold set match a question
already accepted. The reason is recorded as `duplicate_effective_question`. EDGAR also
rejects byte-identical proposals (`duplicate_proposal`).

### 2.9 No quotas: generate everything

There are no quotas and no target sizes. Every candidate that passes all checks is kept, at
every distinct context size its neighbourhoods produce, up to 60 records. The output size
therefore follows the data; `metadata.coverage` reports how many examples were generated for
each difficulty and observed context size. A balanced subset is filtered from this full output
afterwards (section 2.11).

Generation stops when the candidate supply runs out. EDGAR enumerates a finite candidate set
and, by default, tries every candidate (`--max-candidates-per-level 0`). Broker proposals are
drawn deterministically without end, so each level stops after `--max-candidates-per-level`
proposals (default 400,000). A positive cap also shortens EDGAR runs for quick experiments.

Because a full run can produce millions of examples, each base question's context variants
are verified together as soon as they are produced and then spooled to disk. Memory use does
not grow with the number of examples.

### 2.10 Everything is deterministic

The generators use no random numbers. Every choice that would otherwise be random is a
SHA-256 hash of its inputs: the broker's proposals (cutoff, ticker, anchor report, firms,
window, threshold), EDGAR's unit order and per-unit rotation, and EDGAR's L3 peer period. The
order of each context is a fixed hash order keyed on `[base_id, radius, evidence_id]`, so gold
records do not cluster at the top. Running a generator again on the same raw file produces the
same benchmark on any machine, operating system, Python version or `PYTHONHASHSEED`. Each
run's `metadata.config.ordering` records this policy.

Everything that legitimately differs between runs (timestamps, platform, Python version, file
paths) is kept out of the data files and stored only in the run-metadata file (section 5.2).
To compare two runs, compare `items_sha256` in their metadata files: it is computed from the
decoded rows, so it does not depend on the Parquet library version.

The `.audit.parquet` sidecar counts every candidate by level, template and reason. It also
logs informative candidates in detail, with per-radius outcomes: accepted ones, and ones whose
neighbourhoods failed for a substantive reason. Early rejections, and candidates whose only
neighbourhood outcomes were duplicates of a smaller radius or larger than the size cap, are
counted but not logged; otherwise the file would grow to gigabytes.

### 2.11 The balanced subset

The full benchmark is uneven by design: context sizes and levels follow the data. For
experiments that compare sizes or levels, each generator then filters a **balanced subset**
from the published full file and saves it as a separate file (`<name>.filtered.parquet`). The
full file is kept unchanged.

For every difficulty (L1 to L5) and every context size from 5 to 50 in steps of 1, the subset
keeps up to 10 examples. All four numbers are options: `--filter-per-size`,
`--filter-min-size`, `--filter-max-size` and `--filter-size-step`. With the defaults that is
5 levels × 46 sizes × 10 = 2,300 examples at most per domain.

Within each difficulty × size, examples are ranked by the SHA-256 of their `base_id`, and the
first 10 are kept. This has three consequences:

* **No randomness.** The same full file always gives the same subset.
* **Matched questions survive.** A base question with a low hash wins at every size where it
  appears, so many context variants of the same question are kept together. Size comparisons
  can still use matched `base_id` families (section 7).
* **Subsets nest.** A smaller `--filter-per-size` always selects a subset of a larger one.

A difficulty × size with fewer than 10 examples keeps all of them. `filter_report` in the
subset's metadata lists, for every stratum, how many examples were available and how many were
selected; the log warns about the smallest shortfalls. To try other settings without
regenerating, run `filter_benchmark.py --input <name>.parquet` with the new options.

---

## 3. EDGAR benchmark

### 3.1 The evidence unit and why revisions matter

One EDGAR evidence record is **one reported value of one XBRL concept for one measured
period, as reported in one filing**. Its fields are:

* company: `cik`, `ticker`, `entity_name`
* metric: `taxonomy`, `concept`, `item`, `label`, `unit`
* measured period: `start`, `end`
* value: `val`
* filing version: `accn`, `form`, `filed`
* provenance: `source_url`
* ID: `evidence_id`

The key fact behind the design is that **the same period is reported many times**. Fiscal
2023 revenue first appears in the FY2023 10-K. It appears again as the prior-year comparative
in the FY2024 10-K, and possibly in amendments. The later values can differ because of
restatements, recasts, discontinued operations or reclassification.

The records sharing `(cik, taxonomy, concept, unit, start, end)` therefore form a **series**:
the version history of one number. The EDGAR questions are built around reasoning over these
version histories, which is the core "financial memory" problem: *which version of a fact
was current at a given time, and how did it change?*

### 3.2 Scope and eligibility

**Metric families.** There are 50 `item` values covering 53 us-gaap concepts, defined once,
as a single list (`ITEMS`), in `download_edgar.py` and imported by the generator. `revenue`
groups four concepts; every other family is exactly one concept, and its name is a readable
label of that concept (for example `GrossProfit` → `gross_profit`). All values are in USD
except the two EPS families (USD/shares).

| # | Statement | item | XBRL concept(s) | unit |
|---|---|---|---|---|
| 1 | Income statement | revenue | RevenueFromContractWithCustomerExcludingAssessedTax, RevenueFromContractWithCustomerIncludingAssessedTax, Revenues, SalesRevenueNet | USD |
| 2 | Income statement | net_income | NetIncomeLoss | USD |
| 3 | Income statement | diluted_eps | EarningsPerShareDiluted | USD/shares |
| 4 | Income statement | operating_income | OperatingIncomeLoss | USD |
| 5 | Income statement | gross_profit | GrossProfit | USD |
| 6 | Income statement | cost_of_revenue | CostOfRevenue | USD |
| 7 | Income statement | cost_of_goods_and_services_sold | CostOfGoodsAndServicesSold | USD |
| 8 | Income statement | research_and_development_expense | ResearchAndDevelopmentExpense | USD |
| 9 | Income statement | selling_general_and_administrative_expense | SellingGeneralAndAdministrativeExpense | USD |
| 10 | Income statement | interest_expense | InterestExpense | USD |
| 11 | Income statement | interest_and_debt_expense | InterestAndDebtExpense | USD |
| 12 | Income statement | income_tax_expense_benefit | IncomeTaxExpenseBenefit | USD |
| 13 | Income statement | pretax_income | IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest | USD |
| 14 | Income statement | pretax_income_before_equity_method_investments | IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments | USD |
| 15 | Income statement | basic_eps | EarningsPerShareBasic | USD/shares |
| 16 | Income statement | restructuring_costs | RestructuringAndRelatedCostIncurredCost | USD |
| 17 | Income statement | goodwill_impairment | GoodwillImpairmentLoss | USD |
| 18 | Income statement | asset_impairment_charges | AssetImpairmentCharges | USD |
| 19 | Income statement | advertising_expense | AdvertisingExpense | USD |
| 20 | Income statement | operating_lease_cost | OperatingLeaseCost | USD |
| 21 | Income statement | income_available_to_common_shareholders | NetIncomeLossAvailableToCommonStockholdersBasic | USD |
| 22 | Income statement | continuing_operations_income | IncomeLossFromContinuingOperations | USD |
| 23 | Income statement | comprehensive_income | ComprehensiveIncomeNetOfTax | USD |
| 24 | Income statement | other_comprehensive_income | OtherComprehensiveIncomeLossNetOfTax | USD |
| 25 | Income statement | deferred_income_tax_expense_benefit | DeferredIncomeTaxExpenseBenefit | USD |
| 26 | Financial sector | credit_loss_provision | ProvisionForLoanLeaseAndOtherLosses | USD |
| 27 | Financial sector | net_interest_income_expense | InterestIncomeExpenseNet | USD |
| 28 | Financial sector | investment_interest_income | InvestmentIncomeInterest | USD |
| 29 | Financial sector | noninterest_income | NoninterestIncome | USD |
| 30 | Financial sector | noninterest_expense | NoninterestExpense | USD |
| 31 | Financial sector | net_policyholder_benefits_and_claims | PolicyholderBenefitsAndClaimsIncurredNet | USD |
| 32 | Cash flow | operating_cash_flow | NetCashProvidedByUsedInOperatingActivities | USD |
| 33 | Cash flow | capital_expenditure | PaymentsToAcquirePropertyPlantAndEquipment | USD |
| 34 | Cash flow | investing_cash_flow | NetCashProvidedByUsedInInvestingActivities | USD |
| 35 | Cash flow | financing_cash_flow | NetCashProvidedByUsedInFinancingActivities | USD |
| 36 | Cash flow | share_based_compensation | ShareBasedCompensation | USD |
| 37 | Cash flow | depreciation_depletion_and_amortization | DepreciationDepletionAndAmortization | USD |
| 38 | Cash flow | intangible_asset_amortization | AmortizationOfIntangibleAssets | USD |
| 39 | Cash flow | common_dividend_payments | PaymentsOfDividendsCommonStock | USD |
| 40 | Cash flow | common_stock_repurchases | PaymentsForRepurchaseOfCommonStock | USD |
| 41 | Cash flow | business_acquisition_cash_payments | PaymentsToAcquireBusinessesNetOfCashAcquired | USD |
| 42 | Cash flow | long_term_debt_issuance_proceeds | ProceedsFromIssuanceOfLongTermDebt | USD |
| 43 | Cash flow | long_term_debt_repayments | RepaymentsOfLongTermDebt | USD |
| 44 | Cash flow | net_interest_paid | InterestPaidNet | USD |
| 45 | Cash flow | net_income_taxes_paid | IncomeTaxesPaidNet | USD |
| 46 | Cash flow | operating_lease_payments | OperatingLeasePayments | USD |
| 47 | Cash flow | investment_purchase_payments | PaymentsToAcquireInvestments | USD |
| 48 | Cash flow | investment_sale_maturity_collection_proceeds | ProceedsFromSaleMaturityAndCollectionsOfInvestments | USD |
| 49 | Cash flow | stock_option_exercise_proceeds | ProceedsFromStockOptionsExercised | USD |
| 50 | Cash flow | equity_compensation_tax_withholding_payments | PaymentsRelatedToTaxWithholdingForShareBasedCompensation | USD |

Coverage varies widely across families. Financial-sector concepts exist mainly for banks
and insurers, and several concepts (goodwill impairment, restructuring) are reported only
in some years. `metadata.item_mix` shows how many examples each family contributed.

Several families are expenses or cash outflows. For these, an "increase" in an L5 question
means numerically higher, not better performance; the L5 wording already states this.

Different revenue concepts are **not merged**. A series is always one exact concept.

**Eligibility filters.** A record is eligible only if:

* its form is 10-K, 10-K/A, 10-Q or 10-Q/A;
* its CIK and accession number are well formed;
* `start ≤ end ≤ filed`;
* its value is finite and numeric.

**Excluded series.** A whole series is excluded as *ambiguous* if either:

* one accession reports the same period twice with different values, filing dates or forms;
  or
* two filings of the series share the same filing date.

Ambiguous series are excluded because "latest", "first" and "consecutive" cannot be defined
for them. Counts of excluded rows and series appear in `metadata.source_audit`.

**Revision requirement (L1–L4).** A question is kept only if at least one of its series has
more than one distinct value among filings up to the cutoff
(`no_observed_revision_as_of_cutoff`). This guarantees that the context holds conflicting
versions of the target number, so taking the first matching row is not enough. L5 is exempt
because it deliberately includes unchanged controls (see section 3.3.5).

### 3.3 Templates

Every EDGAR question names the company three ways (name, ticker and CIK), plus the exact
`taxonomy:concept (unit)`. Every question ends with the shared domain rules and the cutoff
sentence:

> Order filing versions by filed date; start and end identify measured periods. Use only the
> supplied evidence; do not assume historical API availability. Cutoff: …

#### 3.3.1 L1_accession_lookup: the value in a named filing

**Example (illustrative).**

> For Apple Inc. (ticker AAPL, CIK 0000320193), us-gaap:NetIncomeLoss (USD), what net income
> value appears in accession 0000320193-24-000081 for period 2024-03-31 through 2024-06-29?
> Select that one observation. …

**Parameters.**
* one series;
* an `accession` that reported that series;
* the cutoff, which is that accession's filing date.

**Gold.** The single record of the series with that accession, filed on or before the
cutoff.

**Why it is not trivial.** Because of the revision requirement, the context always holds
other versions of the same period, with different accessions and different values. It also
holds the other periods reported in the same accession. The method must match on accession
**and** period, not on either one alone.

**Private answer.** `{"value": "21448000000"}`.

#### 3.3.2 L2_revision_threshold: material consecutive revisions

**Example (illustrative).**

> For Apple Inc. (…), period 2024-03-31 through 2024-06-29, which consecutive-filing
> revisions changed the value by at least 5% in absolute terms? The later filing must be
> dated 2024-08-02 through 2025-08-01, inclusive. Use 100 * abs(new-old)/abs(old),
> excluding zero baselines. Return both observations for every qualifying revision; its
> predecessor may predate the window. …

**Parameters.**
* one series;
* a cutoff, taken from the series' filing dates;
* `window_start` = cutoff minus 90, 365 or 730 days;
* `threshold` ∈ {1, 5, 10, 20} percent.

**Gold.** Order the series' filings up to the cutoff by `filed`. Each adjacent pair
(earlier, later) qualifies when all three hold:

* the later filing is dated on or after `window_start`;
* the earlier value is not zero;
* `100·|later − earlier| ≥ threshold · |earlier|`.

Gold is the union of both records of every qualifying pair. If two qualifying revisions are
chained, the shared middle record counts once.

**Why it is harder.** The method must order versions, compute percentage changes and apply
an asymmetric window: only the *later* filing must fall inside it, and the predecessor may
predate it. The gold size varies, so the method cannot stop after a fixed number of
records. The comparison uses exact rational arithmetic (`Fraction`), so the result has no
floating-point edge cases. Questions with no qualifying revision are rejected
(`empty_gold`).

**Private answer.** `{"qualifying_transitions": [[earlier_id, later_id], ...]}`.

#### 3.3.3 L3_latest_two_periods: latest values as of the cutoff

**Example (illustrative).**

> For Apple Inc. (…), us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax (USD), what
> are the latest reported revenue values for periods 2022-09-25 through 2023-09-30 and
> 2023-10-01 through 2024-09-28? Return one latest observation per period. …

**Parameters.**
* two series of the same company, concept and unit with different periods (any two periods,
  quarterly or annual);
* a cutoff, which is a filing date of one of the two series.

**Gold.** For each period, the record with the greatest `filed` on or before the cutoff.

**Why it is harder.** The method must group by period and take the latest version of each.
A typical distractor is an older version of the same period, or the right period from a
newer filing that falls after the cutoff. The second kind can never appear in the context,
so the trap is to assume a later version exists.

**Private answer.** `{"values": ["383285000000", "391035000000"]}`.

#### 3.3.4 L4_filing_boundary: change across a filing date

**Example (illustrative).**

> For Apple Inc. (…), period 2024-03-31 through 2024-06-29, how did the reported value change
> across 2025-05-02? Select the last filing before that date and the first filing on or after
> it. Calculate later minus earlier. Return both observations. …

**Parameters.**
* one series;
* `boundary`, one of the series' filing dates other than the first (the first has no
  earlier filing to compare with);
* a cutoff, a filing date on or after the boundary.

**Gold.** The latest record filed strictly before the boundary, and the earliest record filed
on or after it (and on or before the cutoff).

**Rejections.** If the two values are equal, the question is rejected
(`unchanged_endpoints`). Every L4 question therefore describes a real revision.

**Why it is harder.** The method needs two directional selections around a date, with
asymmetric inclusion (`<` versus `≥`). The context usually holds further versions on each
side, which look like plausible endpoints.

**Private answer.** `{"change": "-312000000"}`.

#### 3.3.5 L5_annual_vintages: did revisions change the year-over-year story?

**Example for revenue (illustrative).**

> Did later filings raise, lower, or leave unchanged reported year-over-year revenue growth?
> For each filing version calculate 100 * (current-year revenue / prior-year revenue - 1),
> then compare latest minus initial in percentage points. For Apple Inc. (…), compare annual
> periods 2022-09-25 through 2023-09-30 (prior year) and 2023-10-01 through 2024-09-28
> (current year). Use the earliest eligible annual filing containing BOTH periods and the
> latest such filing. Both values within each calculation must come from the SAME accession.
> Return all four supporting observations, even if the conclusion is unchanged. …

For the other metric families, the task asks instead whether later filings changed the
*direction* of the year-over-year change: whether it increased, decreased or stayed the
same. It adds: "Increase means numerically higher, not necessarily better economic
performance." For example, a larger capital-expenditure payment counts as an increase.

**Parameters.** Two adjacent annual series:

* both periods are 350–378 days long;
* their lengths differ by at most 7 days;
* the current year starts the day after the prior year ends.

There is also a cutoff.

**Vintages.** A *vintage* is an annual-form accession (10-K or 10-K/A) that reports **both**
periods on the same filing date.

**Gold.** The four records from the earliest and the latest vintage filed on or before the
cutoff.

**Rejections.**
* fewer than two vintages (`need_two_shared_vintages`);
* a vintage that reports one period twice, or vintages with the same filing date
  (`ambiguous_vintage`);
* revenue with a nonpositive prior-year base (`nonpositive_revenue_baseline`).

**How candidates are proposed.** L5 candidates are not sampled at random. The generator
lists every valid pair of adjacent annual periods. For each pair, every filing date where
both periods were reported together, except the first, can serve as a cutoff. Candidates
are visited in a fixed hash order.

**Why it is hardest.** The method must:

* recognize that one accession contains several periods;
* pair values within a filing, not across filings;
* find the first and last vintages;
* return four records even when nothing changed.

**Unchanged controls.** These are intentional. Many L5 questions have
`values_revised = false`, because the latest vintage repeats the initial numbers. A method
cannot succeed by assuming that a revision happened. `metadata.answer_mix` reports the share
of revised and unchanged L5 questions.

**Private answer.** `initial_accession`, `latest_accession`, `initial_yoy_change`,
`latest_yoy_change`, `initial_direction`, `latest_direction`, `direction_changed`,
`values_revised`. Revenue questions also include `initial_growth_pct`, `latest_growth_pct`,
`growth_change_percentage_points` and `growth_revision`.

### 3.4 How EDGAR candidates are proposed

EDGAR does **not** sample proposals. It enumerates every *structural candidate* exactly once
and tries each of them. A structural candidate is one
combination of parameters that the data make possible:

| Level | Unit | Candidates per unit |
|---|---|---|
| L1 | series | one per filing (that filing's accession; cutoff = its filing date) |
| L2 | series | filings × 3 windows (90/365/730 days) × 4 thresholds (1/5/10/20%) |
| L3 | series | one per filing, paired with a peer period of the same company, concept and unit (peer chosen by hash) |
| L4 | series | every boundary filing except the first × every cutoff filing on or after it |
| L5 | adjacent annual pair | every shared-accession filing day except the first |

**Pre-screen.** Most EDGAR series are reported once, or re-reported with the same value. A
question on such a series can never pass the revision requirement of L1 to L4. Before
enumerating, the generator therefore drops every candidate that the cheap checks would
certainly reject, using facts computed once per series:

| Level | A candidate is kept only if |
|---|---|
| L1 | the named filing is a valid version, and the series shows two distinct values by the cutoff |
| L2 | at least one consecutive revision filed inside the window meets the threshold |
| L3 | both periods have a version by the cutoff, and at least one shows two distinct values |
| L4 | both endpoints exist and their values differ |
| L5 | (no pre-screen: L5 does not require a revision, and almost every candidate passes) |

These are exactly the conditions behind the rejection reasons `invalid_or_ambiguous_series`,
`missing_endpoint`, `unchanged_endpoints`, `empty_gold` and
`no_observed_revision_as_of_cutoff`. The self-test checks, candidate by candidate, that the
pre-screen keeps a candidate if and only if those checks would accept it. No rule changes: an
uncapped run accepts the same base questions as without the pre-screen. The audit counts the
dropped candidates under `prescreened_out`.

**Interleaving.** Units are put in a fixed hash order and visited round-robin. Round *r*
takes one candidate from every unit that still has candidates left, starting from a
hash-derived offset within each unit. The full candidate set is the same as walking one
series to the end before moving to the next. The order differs: the first questions come
from many different companies and series, instead of a single series supplying many
near-identical questions. This matters when a cap is set: a capped run still covers many
series.

**Cap.** `--max-candidates-per-level 0` (the default) means no cap: the generator stops when
every candidate has been tried. A positive value caps the number of candidates per level that
pass the pre-screen. A capped run therefore spends its whole budget on questions that can be
accepted; nearly every capped candidate becomes a base question, so the cap is close to the
number of base questions per level.

**Diversity report.** `metadata.diversity` reports, for each level, how many distinct base
questions, companies, series and families the published examples come from. Check it after
generation to confirm that no small set of series dominates.

**Why the cutoff is a filing date.** Filings are sparse (about four per year per series). A
random calendar day would usually fall between filings and produce many duplicate
questions.

### 3.5 EDGAR neighbourhoods and distractors

A neighbourhood contains every eligible record that meets all of these conditions:

* same company (`cik`) and same metric family (`item`) as the question;
* any concept within that family (so `Revenues` and `RevenueFromContract…` can appear
  together);
* any period, quarterly or annual;
* filed within `r` days of any gold record's filing date;
* filed on or before the cutoff.

Distractors are therefore drawn from four sources:

| Source | Example |
|---|---|
| Other versions of the target period | Q2 2024 net income in the original 10-Q and in the next year's 10-Q comparative |
| Other periods in the same filing | Year-to-date and prior-year comparatives in the same 10-Q |
| Sibling concepts | `Revenues` next to `RevenueFromContractWithCustomerExcludingAssessedTax` |
| Neighbouring filings | The 10-Q filed one quarter before the target 10-K |

`diagnostics.same_series_distractors` counts distractors from the question's own series.
These are the hardest negatives.

---

## 4. Broker benchmark

### 4.1 The evidence unit and the prefilter

One broker evidence record is **one analyst price-target report**. Its fields are `date`,
`ticker`, `firm`, `currentPriceTarget`, `priorPriceTarget` and `evidence_id`. The date is
the UTC calendar date of Yahoo's grade timestamp.

Before any question is generated, the raw records pass the `complete_positive_targets_v1`
prefilter. A record must have a date, a ticker and a firm. Both price targets must be finite
and positive. Exact duplicates on the five projected fields are removed.

Every rule that says "latest" or "earliest" refers to this filtered collection. The domain
rules sentence at the end of each question says so:

> Match ticker and firm names exactly. All supplied reports have both targets available;
> latest and earliest refer to this report collection.

### 4.2 Templates

There are two templates per level, used in alternation, so each level mixes two question
types. Each level performs the operation listed in section 2.4, and every question asks for an
analyst signal a reader would actually use: how big a revision was, how much analysts
disagree, which way sentiment is moving, and who moved more.

Revisions are always measured **relative to the target being replaced**,
`100 * (later - earlier) / earlier`, never in dollars. A $10 raise means something very
different on a $20 stock and on a $1,000 stock; a 10% raise means the same thing on both. This
makes every threshold and every comparison meaningful across stocks and across firms. All
arithmetic is exact (decimal and rational), so there are no floating-point edge cases.

#### 4.2.1 L1: one report's revision (`L1_revision_size`, `L1_revision_stance`)

**Examples (illustrative).**

> By what percentage did Morgan Stanley revise its NVDA price target in its report dated
> 2024-05-23? Measure the revision against the target it replaced: 100 * (currentPriceTarget -
> priorPriceTarget) / priorPriceTarget. Select the one report matching this ticker, firm and
> date. …

> Did Morgan Stanley raise, cut or maintain its NVDA price target in its report dated
> 2024-05-23, and to what level? Compare currentPriceTarget with priorPriceTarget. Select the
> one report matching this ticker, firm and date. …

**Economic meaning.** The size and direction of a single analyst action: the most basic
analyst signal, and the unit that the higher levels aggregate.

**Parameters.** An anchor report (picked by hash) fixes the ticker, the firm and the date.

**Gold.** The one report with that ticker, firm and date. If the same firm filed two reports
on the same day, the question is rejected.

**Distractors.** The same firm on other days, and other firms on the same day.

**Private answer.** `revision_pct` (size) or `stance` = raised / cut / maintained (stance),
plus both targets.

#### 4.2.2 L2: material revisions in a window (`L2_material_raises`, `L2_material_cuts`)

**Example (illustrative).**

> Which analysts materially raised their NVDA price targets between 2023-11-25 and
> 2024-05-23, including both dates? Count a report as a material raise when it lifts the
> target by at least 10% of the target it replaced: 100 * (currentPriceTarget -
> priorPriceTarget) >= 10 * priorPriceTarget. Select every qualifying report, from any firm. …

`L2_material_cuts` asks the mirror question: reports that lowered the target by at least the
threshold, `100 * (priorPriceTarget - currentPriceTarget) >= threshold * priorPriceTarget`.

**Economic meaning.** Revision momentum. A cluster of material raises (or cuts) across firms
is the classic "estimate revision" signal; small housekeeping adjustments are excluded by the
threshold.

**Parameters.**
* a ticker;
* a window that ends on the anchor report's date and starts 30, 90, 180 or 365 days
  earlier;
* a threshold of 5%, 10% or 20% of the replaced target.

**Gold.** Every report for the ticker, from any firm, inside the window that passes the
threshold. Both resolvers compare exactly: the resolver with rational division, the contract
evaluator by cross-multiplying with the positive prior target.

**Why it is harder.** Gold size varies and the method must compute the revision for every
report. Gold can also cover several firms.

**Private answer.** `qualifying_report_count`, `qualifying_firm_count` and
`qualifying_firms` (how broad the move is).

#### 4.2.3 L3: prevailing views (`L3_analyst_disagreement`, `L3_relative_conviction`)

**Examples (illustrative).**

> How far apart are Morgan Stanley and Goldman Sachs on NVDA? Use each firm's prevailing view:
> its most recent report dated on or before 2024-06-30. Measure the disagreement as 100 *
> (higher currentPriceTarget / lower currentPriceTarget - 1). Select the two prevailing
> reports, one per firm. …

> Morgan Stanley covers both NVDA and AMD. In its most recent report on each stock dated on or
> before 2024-06-30, on which stock did it revise its price target more favourably, measured
> as 100 * (currentPriceTarget - priorPriceTarget) / priorPriceTarget? Select the two reports,
> one per ticker. …

**Economic meaning.** Disagreement between two firms' current views on one stock (dispersion
of analyst opinion), and one firm's relative conviction between two stocks it covers. Both
depend on each group's *prevailing* view, which is exactly its latest report as of the cutoff.

**Gold.** The latest report of each (ticker, firm) group on or before the cutoff: two reports.

**Distractors.** Earlier reports from the same firms, and reports from other firms.

**Private answer.** Disagreement: `prevailing_targets`, `disagreement_pct` and
`more_bullish_firm` (null if equal). Conviction: `latest_revisions` with each `revision_pct`,
and `more_favourable_ticker` (null if equal).

#### 4.2.4 L4: one firm's change of view (`L4_reaction_across_date`, `L4_drift_over_window`)

**Example (illustrative).**

> How did Morgan Stanley's view on NVDA change across 2024-05-23? Compare its prevailing target
> going into 2024-05-23 (its most recent report dated before 2024-05-23) with the first target
> it published from 2024-05-23 to 2024-06-30, including both dates, measuring the revision as
> 100 * (later currentPriceTarget - earlier currentPriceTarget) / earlier currentPriceTarget.
> Select both reports. …

`L4_drift_over_window` instead compares the firm's first and last report inside a window of
30, 90, 180 or 365 days: how far its view drifted over a quarter or a year.

**Economic meaning.** How a firm reacted around a date when the stock was being re-rated (the
boundary is a day on which some firm published a report on the ticker), or how far its view
drifted over a period.

**Parameters.**
* The boundary is the anchor report's date, or the window ends on it.
* The firm is chosen only among firms with reports on both sides of the boundary, or with
  at least two distinct report dates in the window
  (`insufficient_temporal_coverage` otherwise).

**Gold.** The two endpoint reports. They must be distinct (`endpoints_not_distinct`).

**Private answer.** `revisions` for the firm: both dates and targets, `change_dollars`,
`change_pct` and `stance`.

#### 4.2.5 L5: which firm turned more bullish (`L5_stronger_reaction`, `L5_stronger_drift`)

**Example (illustrative).**

> Across 2024-05-23, which firm turned more bullish on NVDA: Morgan Stanley or Goldman Sachs?
> For EACH firm, compare its prevailing target going into 2024-05-23 (its most recent report
> dated before 2024-05-23) with the first target it published from 2024-05-23 to 2024-06-30,
> including both dates (four reports in total), measuring the revision as 100 * (later
> currentPriceTarget - earlier currentPriceTarget) / earlier currentPriceTarget. A smaller
> percentage cut counts as more bullish. Return reports for both firms, not only the winner. …

`L5_stronger_drift` asks the same about the firms' first and last reports inside a window.

**Economic meaning.** Relative sentiment shift: which of two competing firms updated its view
more favourably. Comparing in percent matters here, because two firms rarely start from the
same target: a $20 raise from $100 (+20%) is a stronger move than a $20 raise from $200 (+10%).

**Gold.** Both endpoints for each of the two firms: four reports.

**Rejections.** If the two firms' percentage revisions are equal, there is no winner, and the
candidate is rejected (`tied_comparison`).

**Why it is hardest.** The method must apply the endpoint rule twice, per firm. The question
is phrased as a comparison, which tempts a method to return only the winner's reports; the
question explicitly forbids this. The note "A smaller percentage cut counts as more bullish"
removes ambiguity about the sign.

**Private answer.** `revisions` for both firms, plus `more_bullish_firm`.

**The structured gold contract.** It is stored in `golden_conditions` and rendered in
`diagnostics.golden_conditions_sql_like`. For an `L5_stronger_reaction` question, it reads as
the union of four single-row selections:

```
(SELECT evidence_id FROM prefiltered_reports WHERE date <= '2024-06-30' AND ticker = 'NVDA'
   AND firm = 'Morgan Stanley' AND date < '2024-05-23'
   QUALIFY DENSE_RANK() OVER (PARTITION BY ticker, firm ORDER BY date DESC) = 1 /* REQUIRE EXACTLY ONE ROW; REJECT TIES */)
UNION (… firm = 'Morgan Stanley' AND date >= '2024-05-23' … ORDER BY date ASC …)
UNION (… firm = 'Goldman Sachs'  AND date <  '2024-05-23' … ORDER BY date DESC …)
UNION (… firm = 'Goldman Sachs'  AND date >= '2024-05-23' … ORDER BY date ASC …)
```

### 4.3 How broker candidates are proposed

For proposal number *n* of a level:

1. Pick the template, alternating within the level.
2. Derive the cutoff from a hash of (template, *n*): a calendar day between the earliest and
   latest report dates. Across proposals, cutoffs spread evenly over the whole range.
3. Pick the ticker and an *anchor* report on or before the cutoff the same way. The anchor
   fixes the dates for lookups, windows and boundaries, which guarantees that relevant
   evidence exists near those dates.
4. Pick firms, again by hash, only among those with the date coverage the template needs;
   likewise the window length and the threshold.

No random numbers are involved, so proposal *n* is the same on every run. Broker reports are
dense (many firms, many days), so evenly spread cutoffs rarely produce duplicates. This is why the two domains sample cutoffs differently. Both policies are
recorded in `metadata.policies`.

### 4.4 Broker neighbourhoods and distractors

A neighbourhood contains every prefiltered report of the question's ticker(s), **from any
firm**, dated within `r` days of any gold report's date and on or before the cutoff. At
`r = 0` it contains only reports from the gold dates themselves. That context is still
valid when other firms reported on those days.

Distractors therefore come from two sources:

* the same firm on nearby days. These are counted in
  `diagnostics.same_firm_distractors`, and they are the hardest negatives for L3–L5.
* other firms on the same or nearby days. These are hard for L1 and L2.

---

## 5. From candidate to published example

Both generators follow the same pipeline for every candidate. Each step that can fail
records its reason in the audit file.

```
propose parameters ─► resolve gold on the full history ─► domain checks (revision, ties)
      │                         │                                  │
      └─ rejected: reason ◄─────┴──────────────────────────────────┘
                                │
          independent contract evaluation must agree
                                │
          effective-question deduplication
                                │
   for each radius r in (0, 7, 14, 30, 60, 90, 180, 365, 730):
        neighbourhood(r) ─► different from every smaller radius's neighbourhood?
                         ─► at most --max-context-size records (default 60)?
                         ─► gold strictly inside (at least one distractor)?
                         ─► context alone gives the same gold (and answer)?
                         ─► accept: hash-order the evidence, build example `<base_id>_<size>`
                                │
   verification of the base question's variants (both implementations, neighbourhood
   completeness, question text regenerated from parameters, content-hash IDs,
   family nesting) ─► spool to disk
                                │
   after the last candidate: write the three Parquet files, read every row back and
   re-check it, then move all three into place together ─► publish the full benchmark
                                │
   filter the published file: up to 10 per difficulty × size, sizes 5..50 (section 2.11)
   ─► publish the balanced subset as a separate file
```

### 5.1 Fields of a published example

| Field | Meaning |
|---|---|
| `example_id` | `<base_id>_<context_size>` |
| `base_id` | Shared by every context variant of one question |
| `domain`, `difficulty`, `template_id` | Stratification keys |
| `entity_ciks` | The companies involved |
| `question`, `cutoff` | What the method sees (plus the evidence) |
| `evidence_list` | Natural neighbourhood in a fixed hash order; fields defined by `metadata.evidence_schema` |
| `golden_evidence_ids`, `distractor_ids` | Sorted; together they partition the evidence |
| `context_size`, `gold_count`, `gold_fraction`, `adjacency_radius_days` | Context descriptors |
| `parameters` | The machine-readable question; `question` is regenerated from it during verification |
| `golden_conditions` | The gold contract, read by the independent evaluator |
| `private_answer` | The answer implied by the gold evidence (decimal strings); hidden from methods |
| `snapshot_hash` | Identifies the evidence snapshot the example was built from |
| `diagnostics` | Domain extras: `source_history_count`, distractor counts, EDGAR `item`, broker SQL rendering |

Only `question` and `evidence_list` ever reach a retrieval method.

### 5.2 Output files

Each generator writes three Parquet files beside each other (shown for EDGAR; broker is the
same with `broker`):

| File | Rows | Contents |
|---|---|---|
| `edgar.parquet` | one per example | The fields of section 5.1. Scalars are typed columns; the three ID lists are lists of strings; `evidence_list`, `parameters`, `golden_conditions`, `private_answer` and `diagnostics` hold canonical JSON text, because their shape varies by template. |
| `edgar.audit.parquet` | one per logged candidate | `level`, `template_id`, `attempt`, `accepted`, `reason`, `base_id`, `neighborhoods` (list of radius, size and reason), and `details` (JSON text: broker cutoff and parameters). |
| `edgar.metadata.parquet` | one per (artifact, key) | Run information for both data files: `artifact` (`benchmark` or `audit`), `key`, `value` (JSON text). It holds the generator, config, coverage, template mix, source provenance, policies, limitations, rejection and candidate counts, and `item_count` / `items_sha256` for each data file. |
| `edgar.filtered.parquet` | one per selected example | The balanced subset (section 2.11): same columns as `edgar.parquet`, rows in their original order. |
| `edgar.filtered.metadata.parquet` | one per key | The subset's run information: filter settings, `filter_report` (available and selected per difficulty × size), coverage, and the source file's `item_count` / `items_sha256`, checked while filtering. |

The data files contain nothing that varies between runs; all run information lives in the
metadata file. `pipeline_common.read_benchmark(path)` (for the full file or the subset) returns
`(metadata, examples)` with every
example decoded back to exactly the dictionary the generator produced, after checking the row
count and checksum, so `retriever_payload(example, schema)` applies unchanged. Raw downloads
(`artifacts/raw/*.json`) keep the fam-envelope-v1 JSON format.

---

## 6. The two domains side by side

| Level | EDGAR | Broker | Shared skill |
|---|---|---|---|
| L1 | Value in a named accession for a named period | Size or direction of a named firm's revision on a named date | Exact multi-key match among near-duplicates |
| L2 | Consecutive filing revisions ≥ threshold % (later filing in window) | Material raises or cuts (≥ X% of the replaced target) in a window | Computed filter; variable gold size |
| L3 | Latest version of each of two periods | Two firms' prevailing targets (disagreement) or one firm's latest revisions on two stocks (conviction) | Argmax by date per group, as of cutoff |
| L4 | Versions either side of a filing-date boundary | One firm's revision across a date or over a window, in % | Directional temporal endpoints |
| L5 | Earliest and latest annual vintages containing both years | Which of two firms turned more bullish, in % | Two-level composition; 4 records; no shortcut via the conclusion |

The main conceptual difference: **EDGAR is about versions of the same fact over time**
(revisions and vintages). **Broker is about events from many sources over time** (reports by
competing firms). A method that represents time well (for example, the temporal knowledge
graph) may help on both, but through different structures.

---

## 7. Known biases and how to analyse around them

* **Uneven sizes and template mix.** With no quotas, the full benchmark's context sizes
  follow the data: very small contexts (two or three records: the gold plus one or two
  distractors) appear alongside contexts of up to 60 records, and the levels and templates are
  not balanced. Use the balanced subset (section 2.11) for comparisons across sizes and
  levels, and check its `filter_report` for strata that fell short of 10. Template proportions
  inside a stratum are still not forced to be equal; see `metadata.template_mix`.
* **Size-cap bias.** Questions whose every neighbourhood exceeds 60 records (for example an L2
  question with many qualifying reports on a heavily covered ticker) never appear. The audit
  counts them under `context_too_large`.
* **Context variants are not independent.** Compare context sizes using matched `base_id`
  families, not pooled accuracy per size. Statistical tests should cluster by `base_id`.
* **Gold-centred neighbourhoods.** Gold sits at the temporal centre of its context. A method
  that exploits "pick the records in the middle of the date range" could score above chance.
  The fixed hash order hides the position in the list, but not in time.
* **Snapshot, not point-in-time data.** The data are today's snapshot of SEC and Yahoo, not
  what was retrievable on each cutoff date. Observed EDGAR changes are not necessarily
  formal restatements. Broker targets are not split-adjusted, and firm-name aliases are not
  merged.
* **Different proposal policies.** EDGAR cutoffs are filing dates and broker cutoffs are
  hash-derived days spread evenly over the range, so cutoff distributions are not comparable
  across domains.
* **Rejection reasons are informative.** The `.audit.parquet` sidecar (with the counts in
  `.metadata.parquet`) shows how often each rule
  fired. A high rate of `ambiguous_same_day` or `context_gold_mismatch` points to where the
  data are naturally messy. That is also where retrieval methods are likely to struggle.

---

## 8. Where to look in the code

| Concept | EDGAR (`generate_edgar_benchmark.py`) | Broker (`generate_broker_benchmark.py`) |
|---|---|---|
| Templates and question text | `TEMPLATES`, `question()` | `TEMPLATES`, `question_text()` |
| Gold resolver | `resolve()` | `resolve_gold()` |
| Independent evaluator | `contract()`, `evaluate_contract()` | `golden_conditions()`, `evaluate_golden_conditions()` |
| Private answer | `resolve()`, `vintage_answer()` | `private_answer()` |
| Proposals | `propose()`, `annual_candidates()` | `Benchmark.proposal()` |
| Neighbourhoods | `neighborhood()` | `natural_neighborhood()` |
| Acceptance loop | `generate()` | `Benchmark.generate()` |
| Verification | `verify_example()` (per base question, via `ExampleSink`); `verify_all()` in self-tests | `Benchmark.verify_example()`; `verify_all()` in self-tests |
| Shared rules | `pipeline_common.py`: `finalize_question`, `base_identifier`, `verify_common_example`, `FamilyChecker`, `ExampleSink`, `stable_pick` / `stable_order` (determinism) | (same) |
| Output files | `pipeline_common.py`: `ParquetSpoolWriter`, `publish_benchmark`, `read_benchmark`, `read_run_metadata` | (same) |
| Balanced subset | `pipeline_common.py`: `select_balanced`, `filter_benchmark`; standalone `filter_benchmark.py` | (same) |
