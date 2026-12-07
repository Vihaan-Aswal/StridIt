# VMT (working title): Documentation Set

**Product:** a free, offline Windows desktop app for AI video masking (rotoscoping): prompt one frame, track the subject through the video, export a matte (alpha mask) for editing in DaVinci Resolve.
**Version of this set:** 1.3, 7 Dec 2026 (CR-04 VFR matte frame rate; factory-reset baseline & `D:\` dev containment, CR-03 in `12`). **Supersedes:** `project_brief.md` (v1, v2).
**Status:** preparation finished; building starts at milestone M0.

## 1. How this set is meant to be used

Every decision in these documents is backed by one of three kinds of evidence, listed in `12_Evidence_and_Decisions.md`:

| Label | Meaning | Strength |
|---|---|---|
| **MEASURED** | Run on the reference PC with a script in `spikes/`; raw numbers recorded | Strongest |
| **RESEARCHED** | Read from a primary source (paper, repo, licence text, vendor documentation) by the research agent or by Claude; URL recorded | Strong for facts; weak for performance on our hardware |
| **JUDGMENT** | Engineering reasoning with stated assumptions | Weakest; must be replaced by measurement when cheap |

Anything not backed by one of these is marked **UNVERIFIED** or **PENDING** (decision deferred to a named test).

**Changing anything requires evidence.** See section 5 and `12_Evidence_and_Decisions.md` section 4.

## 2. Document map

| # | File | Audience | Answers |
|---|---|---|---|
| 00 | `00_README.md` | Everyone | What is here, how it fits together, the rules |
| 01 | `01_Product_Requirements.md` | Owner (non-technical) | What the product is for, who uses it, what v1 includes and excludes |
| 02 | `02_Software_Requirements.md` | Owner, developers, testers | Numbered functional and non-functional requirements with targets |
| 03 | `03_Architecture.md` | Developers | Processes, components, data flow, memory budget, failure handling |
| 04 | `04_Interface_and_Data_Spec.md` | Developers | Message protocol between processes, on-disk layout, cleanup rules |
| 05 | `05_Media_Pipeline_Spec.md` | Developers | Decode, proxy, export presets, fidelity rules, FFmpeg commands |
| 06 | `06_AI_Pipeline_Spec.md` | Developers | Tracker, crop, matting, refinement, precision, VRAM guard |
| 07 | `07_UI_UX_Spec.md` | Owner, developers | Screens, workflows, controls, states, messages |
| 08 | `08_Test_and_QA_Plan.md` | Developers, testers | Test cases with pass thresholds, test footage, metrics |
| 09 | `09_Build_Plan.md` | Owner, developers | Milestones M0 to M7, tasks, dependencies, done criteria |
| 10 | `10_Risk_Register.md` | Owner, developers | What can go wrong, how we detect it, what we do |
| 11 | `11_Compliance_and_Packaging.md` | Owner, developers | Licences, obligations, installer, uninstall |
| 12 | `12_Evidence_and_Decisions.md` | Everyone | Evidence log, decision records, change-control procedure |
| 13 | `13_Glossary.md` | Everyone | Plain definitions of every technical term used |
| 14 | `14_Developer_Guide.md` | Developers, coding assistants | Repository layout, standards, rules for AI coding assistants |

## 3. Reading order

- **Owner:** 01, then the summary tables of 02, 09, 10, then 12 section 2.
- **Developer or coding assistant:** 14, 03, 04, then the spec for the milestone being built (05, 06 or 07), then 02 and 08 for that milestone's requirements and tests.

## 4. Source of truth and conflicts

If two documents disagree, the higher one wins, and the lower one must be corrected in the same change:

1. `12_Evidence_and_Decisions.md` (decisions and evidence)
2. `02_Software_Requirements.md` (what must be true)
3. `03` to `07` (how it is built)
4. `08`, `09`, `10`, `11`, `13`, `14`
5. `01_Product_Requirements.md` (intent; never contradicts 02)

## 5. Change control in one paragraph

A decision (ID `D-nn`) or requirement (ID `FR-`/`NFR-`) may only be changed through a change request (`CR-nn`) in `12_Evidence_and_Decisions.md`. The request must state the current value, the proposed value, the reason, and **evidence of the right class**: a new MEASURED result on the reference PC for anything about speed, memory, quality or compatibility; a primary-source URL for anything about licences or vendor behaviour. JUDGMENT alone is accepted only for UI wording and layout. When approved, the same change updates every affected document, requirement and test.

## 6. Conventions

| Item | Form |
|---|---|
| Requirement | `FR-xxx` functional, `NFR-xxx` non-functional |
| Decision | `D-nn` (accepted), `P-nn` (pending, with the test that settles it) |
| Evidence | `E-Mnn` measured, `E-Rnn` researched, `E-Jnn` judgment |
| Risk | `R-nn` |
| Test | `T-xnn` (F fidelity, P performance, R resources, D disk, Q quality, C compatibility, I install, U UI) |
| Milestone | `M0` to `M7` |
| Reference PC | Intel i5-10300H, 16 GB RAM, GTX 1650 Ti 4 GB, Windows (details in `02`, section 5) |
| Words | "must" = required, "should" = expected unless a recorded reason says otherwise, "may" = optional |

## 7. Honest limits of the evidence (read this once)

- Every performance number was measured on **one machine** and **one or two clips**. They are reliable for this PC and the tested clip types, not guarantees for other footage.
- **4K matte quality has not been measured** (the end-to-end test used 1080p).
- Only three of the research library's 38 files had an independent reviewer. Research claims that were not confirmed by a measurement are labelled accordingly.
- The research library states a practical support floor of **6 GB VRAM with tensor cores** for this kind of pipeline; the reference PC (4 GB, no tensor cores) is **below** it. Measurements show the tracker and crop-based matting do run here (E-M01 to E-M04), with little headroom and slow Final jobs (R-02).
- The two AI models are non-commercial. The product is a **personal, non-commercial tool**. This is a licence boundary, not a preference (D-01).
