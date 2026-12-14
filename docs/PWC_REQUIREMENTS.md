# PwC exercise requirements

Verified against the original email and attached specification on 2026-12-09.

## Sources

- Original email body and selected headers: `PWC_ORIGINAL_EMAIL.txt` (local reference material, not in this repository).
- Original three-page attachment: `RAG- Feladatkiírás- senior.pdf` (local reference material, not in this repository).
- Full connector-extracted Hungarian text: `PWC_SPECIFICATION_ORIGINAL_TEXT.txt` (local reference material, not in this repository).

The original Hungarian specification is authoritative. The following is an English requirements summary.

## Mandatory requirements

1. Build a working, well-documented, reproducible Agentic RAG chatbot prototype in Python using LangGraph.
2. Choose a real problem/domain. Explain its relevance, the user need, and why agentic RAG is advantageous.
3. Implement a LangGraph agentic workflow with at least five nodes, autonomous decision-making (such as conditional routing), task decomposition and independent execution, and state for intermediate results.
4. Integrate at least two tools. At least one must perform a function beyond retrieval.
5. Implement a dedicated modular RAG subgraph callable from the main workflow, excluded from the main node count.
6. Use a text source of choice, such as PDFs, public datasets or articles. Prioritise quality processing and scalable data integration over quantity.
7. Do not use paid APIs. Choose an open-source LLM suited to local resources and explain trade-offs. Dummy LLMs are explicitly acceptable if this is not possible.
8. Build a simplified Streamlit prototype UI showing the agent's main execution steps and RAG result.
9. Containerise the solution. A Dockerfile is mandatory; docker-compose.yml is optional and advantageous for multiple components.
10. Create a 10–20-question functional evaluation set for the selected problem and evaluate either one node or the whole workflow.
11. Run a simplified load scenario of 50–200 queries. Report basic latency metrics, identify the main bottleneck, and give one or two concrete optimisation suggestions.
12. Deliver the complete project source in a Git repository, the Dockerfile and optional Compose file, and README.md.
13. README.md must include the problem/objective, architecture and design rationale, functional and performance results, and installation/run instructions.
14. Reply to the original email with a GitHub link to the solution.

## Source inconsistency: node count

Page 1 first requires at least five nodes but later says the RAG subgraph does not count toward the “3–5” nodes. Implement at least five main-workflow nodes, excluding the RAG subgraph, to satisfy the stricter explicit instruction.

## Six evaluation criteria

- Code quality and readability.
- Reproducibility.
- Problem relevance and justification.
- Agentic architecture and LangGraph implementation quality.
- Evaluation methodology and conclusions.
- Performance and bottleneck analysis depth.

## Additional project scope

The doctoral sensitive-data compliance runtime integration is mock middleware only. Real performance monitoring and structured logging are project design choices supporting the required analysis; PwC does not prescribe OpenTelemetry or these middleware names.
