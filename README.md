# Congressional Hearing Analysis Over the Decade

> **A method for increasing the quality of health policy legislation**
>
> Joanna Chang · Shawn Lu · Yuxin Zheng

---

## Overview

Congressional hearings are a primary information source for legislators, yet limited time and resources create an information gap that can affect the quality of legislation. This project analyzes healthcare-related congressional hearing transcripts (2005–2024) to surface how discussions and sentiment around healthcare have evolved across major policy milestones - and to illuminate the distinct interests of different stakeholder groups.

**Core policy questions:**
- How have discussions and sentiment around healthcare evolved in the wake of major public health events?
- What are the interests of different stakeholders (government, nonprofit, industry, and academic)?

---

## Dataset

This project builds on [CoCoHD (Congress Committee Hearing Dataset)](https://huggingface.co/datasets/georgia-tech-coc/CoCoHD) from the Georgia Tech FinTech Lab.

| Component | Description |
|---|---|
| `CoCoHD_hearing_details_cleaned` | 32,676 total hearings (1997–2024) with title, committee, chamber, witnesses, date, and `govinfo_id` as primary key |
| `CoCoHD_transcripts` | Full hearing transcripts (~126 MB), downloaded via the HuggingFace Hub API |

### Filtering & Scope

- **Healthcare filter:** keyword match on title (e.g., *health, Medicare, opioid, vaccine, FDA, CDC*) or committee name contains "health"
- **Year range:** 2005–2024
- **Final analysis scope:** 2,406 healthcare-related hearings; 2,348 with at least one transcript

### Policy Phases

| Phase | Period |
|---|---|
| Before ACA | 2004–2008 |
| After ACA | 2009–2013 |
| Before COVID | 2014–2018 |
| After COVID | 2019–2024 |

*ACA = Affordable Care Act*

### Witness Sectors

Hearings are classified into four witness sectors using keyword rules on the `witnesses` field:

| Sector | Count | Key Keywords |
|---|---|---|
| Government | 1,043 | `department of`, `secretary`, `federal`, `cdc`, `fda`, `nih`, `hhs` |
| Academic | 932 | `university`, `professor`, `ph.d`, `research center`, `m.d.` |
| Industry | 806 | `ceo`, `inc.`, `corp`, `pharmaceutical`, `insurance`, `llc` |
| Nonprofit | 729 | `association`, `foundation`, `coalition`, `advocacy`, `non-profit` |

---

## Repository Structure

```
.
├── transcript.ipynb                      # Term frequency analysis
├── textanalysis.ipynb                    # BERTopic topic modeling
├── preprocessing + sentiment analysis.ipynb  # Data preprocessing & VADER sentiment analysis
├── hearing_details.parquet               # Cleaned hearing metadata
├── hearing_data.csv                      # Hearing data (used in transcript analysis)
└── Congressional Hearing Analysis Over the Decade.pdf  # Presentation slides
```

---

## Notebooks

### 1. `transcript.ipynb` - Term Frequency Analysis

Loads all `.txt` transcript files, extracts the year from each document via regex date parsing, and builds term-frequency matrices using `spacy` and scikit-learn's `CountVectorizer`.

**Analyses performed:**
- **Overall top terms** across all 2,394 hearings (VA/veterans, Medicare/Medicaid, students/schools)
- **Top terms by time frame** - separate `CountVectorizer` fits for each four-year policy phase:
  - *2004–2008 (607 docs):* insurance, Medicare, Medicaid, children, veterans
  - *2009–2013 (693 docs):* fiscal, workers, employees
  - *2014–2018 (588 docs):* fiscal, healthcare
  - *2019–2024 (479 docs):* COVID, pandemic, CDC, vaccine
- **Top terms by witness sector** - government, academic, industry, and nonprofit subsamples

**Key libraries:** `spacy`, `scikit-learn` (`CountVectorizer`), `matplotlib`, `pandas`

---

### 2. `textanalysis.ipynb` - Topic Modeling

Combines transcript text with hearing metadata and runs BERTopic to identify latent themes across policy phases and witness sectors.

**Pipeline:**
- Embedding: `all-mpnet-base-v2` (SentenceTransformers)
- Dimensionality reduction: UMAP (`n_neighbors=15`, `n_components=5`, cosine metric)
- Clustering: HDBSCAN (`min_cluster_size=15`)
- Vectorization: `CountVectorizer` with spaCy stop words (`max_df=0.8`)
- Class TF-IDF: `ClassTfidfTransformer(reduce_frequent_words=True)`
- Representation: `KeyBERTInspired`

**Top 5 topics per policy phase:**

| Phase | Representative Topics |
|---|---|
| Before ACA (2004–08) | Worker's rights, food safety, Medicare/managed care, insurance regulation, drug regulations |
| After ACA (2009–13) | Product/workplace safety, veteran health, rights for people with disabilities and children with special needs |
| Before COVID (2014–18) | ACA × worker's rights, border security/drug enforcement, veteran's health, insurance policy |
| After COVID (2019–24) | Reproductive rights, digital health |

**Sector interests inferred from topic modeling:**

| Sector | Suggested Interests |
|---|---|
| Government | Protect enrollees, workers, and communities via coverage programs and risk-regulating agencies |
| Academic | Analyze how health, drug, safety, and insurance policies affect seniors, veterans, and patients |
| Industry | Manage regulation, ensure HIPAA compliance, and R&D in health and medicine |
| Nonprofit | Advocate for affordability, safety, and stability for enrollees, homeowners, and tenants |

**Key libraries:** `bertopic`, `sentence-transformers`, `umap-learn`, `hdbscan`, `scikit-learn`, `spacy`

---

### 3. `preprocessing + sentiment analysis.ipynb` - Preprocessing & Sentiment Analysis

Handles full data preprocessing pipeline and three-stage VADER sentiment analysis.

#### Preprocessing
- Load transcripts from `.txt` files; strip table-of-contents preamble (`CONTENTS` / `C O N T E N T S`)
- Extract hearing year via regex date pattern
- Normalize text: lowercase, remove non-alphanumeric characters, collapse whitespace
- Merge with `hearing_details.parquet` on `govinfo_id`
- Classify witness sectors and create boolean indicator columns

#### Sentiment Analysis (VADER)

**Step 1 - Title-level sentiment**
- Compute VADER compound score (−1 to +1) for each hearing title
- Mean compound ≈ **0.106** (above the VADER positive threshold of 0.05)
- Label distribution: ~41% positive, ~40% neutral, ~19% negative
- Post-COVID (2021+): proportion of negative titles declines, reflecting normalization after the crisis

**Step 2 - Statement-level sentiment**
- Extract witness testimony sections from transcripts using regex (`STATEMENT OF [NAME]` headers)
- Each statement capped at 2,000 characters
- Mean compound ≈ **0.61** - roughly 5× higher than title sentiment
- The ~0.5 gap between statement and title sentiment persists across all four policy phases, suggesting hearings are fundamentally solution-seeking rather than adversarial

**Step 3 - Sector × Year × Chamber cross-reference**
- Mean statement sentiment by sector, plotted over time and across chambers

**Step 4 - Longitudinal sector sentiment**
- Year-by-year mean statement sentiment for each of the four witness sectors

**Step 5 - Sector sentiment across policy phases**

| Sector | Behavior |
|---|---|
| Government | Most stable; ranges 0.56–0.60 across all phases |
| Nonprofit | Sharpest decline: 0.68 (Before ACA) → 0.45 (After ACA), reflecting shift from lobbying to scrutinizing implementation |
| Academic | Gradually positive, evidence-focused |
| Industry | Moderate and consistent |

**Key library:** `vaderSentiment`, `matplotlib`, `pandas`

---

## Key Findings

### Time-Consistent Topics
Veteran health, insurance, food safety, and drug regulation appear across all four policy phases.

### Recent Hot Topics (2019–2024)
Reproductive rights, digital health, and mental health have emerged as dominant themes.

### Sentiment Patterns
- Hearing titles are "strategically controlled" - slightly positive, even during crises
- Witness testimony is consistently and substantially more positive than titles, confirming that hearings function as solution-seeking forums
- Stakeholder sentiment is not static - it shifts systematically across the policy lifecycle from support to scrutiny (most visible in nonprofit witnesses after ACA passage)

### Legislative Recommendations
A well-supported health policy bill would incorporate all four stakeholder lenses:
1. **Protection** (government perspective)
2. **Evidence** (academic perspective)
3. **Workable rules** (industry perspective)
4. **Equity safeguards** (nonprofit perspective)

---

## Setup & Requirements

```bash
pip install pandas spacy scikit-learn matplotlib bertopic sentence-transformers \
    umap-learn hdbscan vaderSentiment pyarrow
python -m spacy download en_core_web_sm
```

### Data Setup

1. Download hearing transcripts from [CoCoHD on HuggingFace](https://huggingface.co/datasets/georgia-tech-coc/CoCoHD) and place `.txt` files in a local `transcripts_cache/` folder.
2. Update the `folder` path variable at the top of each notebook to point to your local `transcripts_cache/` directory.
3. Ensure `hearing_details.parquet` (and `hearing_data.csv` for `transcript.ipynb`) are present in the repo root.

---

## AI Assistance Disclosure

Portions of the code in these notebooks were developed with the assistance of **GitHub Copilot powered by Claude Sonnet** (Anthropic), accessed via Visual Studio Code. AI assistance was used for drafting and refining Python code, structuring the witness sector classification logic, and proofreading analytical write-ups.
