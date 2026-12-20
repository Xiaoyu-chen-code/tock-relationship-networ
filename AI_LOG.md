# AI use log

Xiaoyu Chen · SI 507 · Dates in Ann Arbor local time

## December 8, 2026 — Proposal and check-in

**Request.** I chose the question of how stock relationships affect portfolio
diversification and asked ChatGPT to help draft the proposal and prepare a PDF.

**Kept.** The proposal uses adjusted daily prices, correlation-weighted links,
neighbor rankings, connected groups and a portfolio comparison. It also proposes
comparing adjacency lists with matrix scans on the same data.

**Changed and why.** I clarified that coding had not begun. The progress section
therefore describes the loader and data checks as planned work. The proposal
sets out the intended analysis without claiming measured results.

## December 8, 2026 — Data and implementation

**Request.** I asked ChatGPT to obtain data for that question and generate a
working project that could be put on GitHub.

**Kept.** The assistant generated substantial parts of the project, including
the data downloader and snapshot, Python modules, graph algorithms, Streamlit
and command-line interfaces, tests, benchmark, analysis and documentation.
The saved data and the two independent implementations of connected components
made it possible to compare results on the same input.

**Changed and why.** During the assisted review, an early shortest-path example
was replaced by a two-route example because the original could pass with a stack.
The downloader was also revised to cache only validated price responses and
discard broken entries so a later request could recover. The first walkthrough
was useful for planning the interface demonstration.

## December 13, 2026 — Final checks and recording preparation

**Request.** I supplied the final deliverables and proposal and asked ChatGPT
with Codex to prepare the project, document contributions and explain submission.
My contributions to date were choosing the topic, providing the proposal and
course requirements, and clarifying the project scope and progress.

**Kept.** The assistant retained the historical snapshot and graph design,
updated the source and tests, ran the checks and prepared the repository
documentation, submission instructions and a practice script. It also prepared a narrated practice video from
command output with a synthesized voice. The practice video is a rehearsal aid.

**Changed and why.** The assistant narrowed the specification to one claim
that can be challenged live, made the two routes explicit in its test, and
added interface checks to verify that changing the graph cutoff leaves
portfolio results unchanged. It separated benchmark work counts from elapsed
time to explain why sparse traversal is cheaper. The recording plan now
includes showing the actual test and running it immediately after reading the
claim. The earlier silent demonstration was left out of the repository.
