# OMNI Research Engine

Universal AI Research Engine for intent understanding, multi-source search, web crawling, content extraction, evidence verification, deep research synthesis, and integrations.

> **Project Status:** Initial architecture and repository scaffold. Core modules and runtime dependencies are intentionally not implemented or installed yet.

---

## Project Vision

OMNI Research Engine aims to provide a transparent, modular, and resource-efficient Python research platform capable of taking a user's open-ended research goal, breaking it into structured plans, discovering and crawling relevant sources, extracting verifiable facts, cross-checking evidence, and delivering clear, citation-backed outputs tailored to specific domain profiles.

## Core Objectives

1. **Intent Understanding:** Interpret user queries, ambiguity, constraints, and desired output depth.
2. **Adaptive Planning:** Formulate structured research plans and sub-tasks suited to the domain.
3. **Multi-Source Search & Crawling:** Discover sources and fetch web content responsibly with rate limiting and lightweight HTTP/browser handling.
4. **Structured Extraction:** Convert raw HTML, documents, and feeds into clean, normalized text and structured records.
5. **Evidence & Verification:** Track source provenance and cross-verify claims across independent sources before synthesis.
6. **Deep Research & Synthesis:** Combine verified evidence into coherent, actionable findings.
7. **Domain Profiles:** Adapt research workflows and evaluation criteria via dedicated domain profiles (`business`, `academic`, `technology`, `general`, `jewellery`).
8. **Protocol Integrations:** Support extensible integrations, including the Model Context Protocol (MCP).

---

## Repository Architecture

```text
omni-research-engine/
├── src/
│   └── omni_research/
│       ├── core/             # Configuration, shared primitives, and orchestration
│       ├── intent/           # User intent parsing and scope interpretation
│       ├── planning/         # Research strategy and task decomposition
│       ├── search/           # Multi-source search discovery
│       ├── crawling/         # Lightweight web crawling and politeness controls
│       ├── extraction/       # Content parsing and structured data extraction
│       ├── evidence/         # Provenance tracking and citation records
│       ├── verification/     # Cross-source validation and consistency checks
│       ├── research/         # Deep research pipelines and synthesis
│       ├── storage/          # Local persistence, caching, and database adapters
│       ├── models/           # Domain schemas and lightweight model adapters
│       ├── integrations/     # External tool and ecosystem adapters
│       │   └── mcp/          # Model Context Protocol (MCP) integration
│       └── outputs/          # Report formatting and export serializers
├── profiles/                 # Domain-specific research configurations
│   ├── business/
│   ├── academic/
│   ├── technology/
│   ├── general/
│   └── jewellery/
├── tests/                    # Automated unit and integration tests
│   ├── unit/
│   └── integration/
├── docs/                     # Architecture and design documentation
├── scripts/                  # Developer utility scripts
├── data/                     # Local research data and caches (git-ignored)
├── .github/
│   └── workflows/            # CI workflow definitions
├── .env.example              # Placeholder environment configuration template
├── .gitignore                # Git exclusion rules
├── pyproject.toml            # Python package metadata
└── README.md                 # Project overview
```

---

## Development Principles

- **Private Repository:** Keep all proprietary workflows, local research outputs, and configurations private.
- **Python-First:** Python (`>=3.11`) is the primary implementation language using a standard `src/` layout.
- **Lightweight by Design:** Engineered to run comfortably on constrained hardware (**4 GB RAM, no dedicated GPU**) without heavy local model downloads or container overhead.
- **No Docker Requirement:** Runs directly in a standard local Python environment.
- **No Paid API Lock-In:** Designed without mandatory paid API dependencies.
- **Modular & Well-Documented:** Clear package boundaries so each stage of the research pipeline can be developed, tested, and replaced independently.
- **Security & Privacy:** Credentials, tokens, `.env` files, local databases, research outputs, and browser session artifacts must never be committed to version control.

---

## Local Configuration

When ready to configure a local environment in a future milestone:

1. Copy `.env.example` to `.env` and set only the values needed locally.
2. Keep all local research artifacts, SQLite/local databases, and browser session files under `data/` or git-ignored paths.
