# Steel Material Similarity Analysis Pipeline

An automated system for analyzing steel material data through dual similarity approaches: custom weighted matrices and KNN clustering algorithms.

## Environment Setup

### Dev Container (Recommended)
**Requirements:**
- Docker Desktop (running)
- VS Code + Dev Containers extension

**Launch:**
1. **Container activation**:
   - Select **"Reopen in Container"** notification
   - Alternative: `Ctrl+Shift+P` → "Dev Containers: Reopen in Container"


**Fallback option:** Use Python virtual environment with `requirements.txt` if containers unavailable.

## Directory Layout

```
/workspace/
├── data/                    # Processing utilities
├── models/                  # Similarity & clustering algorithms
├── resources/               # Raw datasets
├── run_taskb.py            # Weighted similarity pipeline
├── run_clustering.py       # KNN neighbor finder
├── ablation_analysis.py    # Comprehensive ablation testing
├── taska.ipynb             # Task A: Analysis & implementation
└── taskb.ipynb             # Task B: Code documentation & pipeline
```

## Execution Commands

### Weighted Similarity Pipeline
```bash
cd /workspace
python3 run_taskb.py         # Output: steel_similarity_results.csv
```
### Ablation Analysis
```bash
python3 ablation_analysis.py    # Comprehensive feature importance analysis
```

### KNN Distance Analysis
```bash
python3 run_clustering.py   # Output: knn_clustering_results.csv
```


## Documentation Notebooks

- **taska.ipynb**: Task A methodology with code walkthrough
- **taskb.ipynb**: Task B analysis converted to pipeline (`run_taskb.py`)

## Result Formats

| Output File | Description |
|-------------|-----------|
| `inventory_dataset.csv` | Task A result |, 
| `top3.csv` | Task B result |, 
| `steel_similarity_results.csv` | The output of running the pipeline same as top3.csv |
| `knn_clustering_results.csv` | K-nearest neighbors output | source_id, similar_id, distance, rank |


## Ablation Analysis

The ablation analysis provides deep insights into feature group contributions and weight sensitivity for the similarity calculations.

### What It Tests

**Feature Group Ablation:**
- **Individual Feature Groups**: Tests each feature type (dimensional, categorical, grade properties) in isolation
- **Feature Removal Impact**: Measures performance drop when removing each feature group

**Analysis Methods:**
- **Distribution Analysis**: Compares similarity score distributions across configurations
- **Ranking Stability**: Measures how consistent top-k recommendations remain
- **Feature Importance**: Quantifies each feature group's contribution to overall similarity
