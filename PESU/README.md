# PES University Phase 1 ESA handoff

**Course:** UE25CS7A1A, M.Tech CSE Project Work Phase 1, Semester III.  
**Assessment window:** 10–11 December 2026. The coordinator's email says the detailed schedule will follow. Confirm the assigned session from the schedule when available.  
**Last updated:** 7 December 2026. This folder contains the university templates, guidelines, and this handoff. The Phase 1 report and ESA deck still need to be drafted.

## Submission rules

Use the 28 November 2026 email from M.Tech coordinator Anjushree K for the submission instructions. Where the two Word guidelines differ on the number of printed copies, the email specifies **one**.

- Get the project guide's approval for the ESA slides before presenting.
- Get the guide's approval for the report before printing and binding.
- Complete the compulsory similarity check through the **PESU Library**. The similarity index must be **strictly below 15%**.
- Attach **only page 1 of the similarity report as the last page** of the printed project report. Email the **complete similarity report** separately to the guide.
- Submit **one beige soft-bound copy** to the department on your assigned ESA day. The written guidelines also specify a transparent outer cover.
- The written guidelines call for uploading the final presentation and user manual to the project repository server. The report contents list the user manual as optional; prepare it as a separate artifact unless the coordinator clarifies otherwise.

## Templates

| File | Use |
| --- | --- |
| [ESA review deck](UE25CS7A1A_ESA%20REVIEW.pptx) | Use this 20-slide PowerPoint as the ESA template. The copy inside the template bundle is byte-identical. |
| [Report guidelines](Report_%20Guidelines_project%20work%20phase-1%20%281%29.docx) | Report structure, formatting, similarity check, and printed submission. |
| [Template bundle](ESA_PPT_REPORT_Template_and_Guidelines/) | Includes the front matter, declaration, acknowledgement, abstract, contents, lists of figures and tables, and Chapter 1 Word templates. |
| [Review 3 working deck](../UE25CS7A1A_%20REVIEW%203.pptx) | Earlier project presentation. Use it as background for the ESA and preserve the existing local edits. |

The report uses A4, 2 cm margins on all sides, Times New Roman 12 pt body text, and 1.5 line spacing. Keep the abstract at **150 words or fewer**. Follow the supplied styles for chapter, section and subsection headings, chapter-wise figure and table numbering, and sequential bracketed references. Start the prescribed header and footer with the Introduction, with only the footer on each chapter's opening page. Replace the sample project text in the Word templates with ANNAlyzer material.

The report should cover the introduction, problem definition, literature review, system requirements, high-level design, detailed design, implementation and pseudocode where useful, Phase 1 conclusion, Phase 2 plan, and references. The ESA deck calls for a problem statement and scope, **4–5 recent papers or products**, actual Review 3 feedback and how it was addressed, design and constraints, methodology, architecture, technologies, progress, a demo walkthrough, results, a Phase 1 summary, and a Phase 2 plan.

## ANNAlyzer project context and evidence

ANNAlyzer uses a Blender inspection cell to study detection and localization of visible blisters on a synthetic injection-moulded battery tray. Relevant steps include rendering clean and defective RGB images with masks, auditing and splitting by capture setup, fitting or training the models, validating them, and reviewing results in the inspection interface.

- **Phase 1 evidence.** Use the [research journal](../Anamoly_detection/JOURNAL.md), [model performance guide](../Anamoly_detection/MODEL_PERFORMANCE.md), [V3 validation report](../Anamoly_detection/reports/V3_validation_report.html), and [V4 Flownomaly report](../Anamoly_detection/reports/V4_validation_report.html). V3 compares PatchCore, AnomalyDINO, and supervised U-Net across red, green, and regular lighting. V4 provides one completed Flownomaly regular-light validation run.
- **Results for submission.** Use verified V1–V4 evidence for the Phase 1 report and ESA presentation. Omit V5 metrics, plots, and images from both.
- **Metric boundaries.** Pixel AUROC, AP, and AUPRO summarize localization. Image-level TP, FP, TN, and FN require per-image decisions at the saved threshold and clean/defective ground truth. Use held-out results to report false alarms. V2–V4 regular clean and defective cohorts used different poses, so those reports mark regular image AUROC and AP as unavailable. V5 can evaluate them with matched regular pairs.
- **Demo boundaries.** The Blender add-on supports four-camera RGB capture. The existing benchmark uses the Front Left view. Use the other views to illustrate capture capability unless a separately documented evaluation supports quantitative claims. [Rendering guide](../Anamoly_detection/README.md) · [Inspection app](../Anamoly_detection/inspection_app/README.md)
- **Phase 2.** Explain proposed physical acquisition and validation, multi-view calibration or reconstruction, and mapping 2D defect locations to a registered 3D tray. Separate the planned work from the completed synthetic inspection experiments. [Technical journal](../Anamoly_detection/JOURNAL.md)

## Tool setup

- Word MCP is registered globally in Codex as `word` on this PC. It uses local stdio and was verified by creating, editing, reading, and exporting a temporary DOCX to PDF. In a fresh session, `codex mcp get word` should show it enabled. [Installed Word MCP version](https://pypi.org/project/office-word-mcp-server/1.1.11/)
- The built-in Documents, Presentations, PDF, and Spreadsheets skills are available. Use the original PESU files as templates and save separate working copies. Check the Word export and slide layout before handing them off.
- Keep company or project assets local unless their transfer is approved. This folder and its templates were untracked when the handoff was written.

## Resume checklist

1. Confirm the assigned ESA slot, official project title and ID, student name and SRN, guide name and designation, and exact Review 3 feedback. Leave any unconfirmed details as placeholders in a working draft. Use a progress percentage only after student or guide confirmation.
2. Check each reported result against its saved V1–V4 source and identify the lighting condition and evaluation split.
3. Draft the Phase 1 Word report and ESA deck in separate working copies. Use one clear same-frame visual comparison showing a render, ground-truth mask, and model heatmap. Prepare a separate user manual if required for the upload.
4. Send the report and deck to the guide for review. Incorporate changes and arrange the PESU Library similarity check. Aim to finish the approval and verification steps by **9 December**, ahead of the ESA window.
5. After approval, append the first page of the similarity report, confirm it is last, and print and bind the single beige copy. Email the full similarity report to the guide and upload the required files to the designated server.

To resume in a new Codex session, open this repository and ask: **“Read PESU/README.md and continue drafting the Phase 1 ESA report and presentation from the supplied PESU templates. Use the saved project evidence, flag missing details, and preserve the originals.”**
