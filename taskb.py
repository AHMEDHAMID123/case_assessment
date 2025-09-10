"""
Steel Data Processing and Similarity Analysis Pipeline

This script replicates the functionality from TaskB notebook using modular functions
from the data processing and similarity modules.
"""

import os
import sys

import numpy as np
import pandas as pd

# Import custom modules
from data.loader import load_data
from data.preprocess import DataProcessorRFO, DataProcessorRP
from models.similarity import (calculate_cross_similarity_dimensions,
                               calculate_similarity_cate_features,
                               calculate_weighted_similarity,
                               get_top_similar_items,
                               similarity_score_grade_prop)


def main():
    """
    Main pipeline function that processes steel data and calculates similarity scores.
    """
    print("Starting Steel Data Processing and Similarity Analysis Pipeline...")

    # =============================================================================
    # Data Loading
    # =============================================================================
    print("\n1. Loading data...")

    # Load RFQ data
    rfq_path = "/workspace/resources/resources/task_2/rfq.csv"
    if not os.path.exists(rfq_path):
        print(f"Error: RFQ file not found at {rfq_path}")
        return

    rfq = load_data(rfq_path, 'csv')
    rfq = pd.read_csv("/workspace/resources/resources/task_2/rfq.csv")
    print(f"   - RFQ data loaded: {rfq.shape[0]} rows, {rfq.shape[1]} columns")

    # Load reference properties
    ref_path = "/workspace/resources/resources/task_2/reference_properties.tsv"
    if not os.path.exists(ref_path):
        print(f"Error: Reference properties file not found at {ref_path}")
        return

    # Load TSV file manually since our loader doesn't handle TSV yet
    reference_properties = pd.read_csv(
        "/workspace/resources/resources/task_2/reference_properties.tsv", delimiter="\t")
    # reference_properties = pd.read_csv(ref_path, delimiter="\t")
    print(
        f"   - Reference properties loaded: {reference_properties.shape[0]} rows, {reference_properties.shape[1]} columns")

    # =============================================================================
    # Data Processing
    # =============================================================================
    print("\n2. Processing reference properties data...")

    # Initialize processor for reference properties
    rp_processor = DataProcessorRP()

    # Process reference properties data
    df_processed = rp_processor.process_data(reference_properties.copy())
    print(
        f"   - Reference properties processed: {df_processed.shape[0]} rows, {df_processed.shape[1]} columns")

    print("\n3. Processing RFQ data...")

    # Initialize processor for RFQ data
    rfq_processor = DataProcessorRFO()

    # Process RFQ data (simpler processing for RFQ)
    rfq_processed = rfq_processor.process_data(rfq.copy())

    print(
        f"   - RFQ data processed: {rfq_processed.shape[0]} rows, {rfq_processed.shape[1]} columns")

    # =============================================================================
    # Data Merging
    # =============================================================================
    print("\n4. Merging datasets...")

    # Merge RFQ with processed reference properties
    merged = rfq_processed.merge(
        df_processed,
        how="left",
        left_on=["steel_grade", "grade_suffix"],
        right_on=["steel_grade", "grade_suffix"]
    )

    # Remove rows with missing IDs
    merged = merged.dropna(axis=1, how='all')
    merged = merged.dropna(axis=0, how='all')
    merged = merged[~merged['id'].isna()]

    print(
        f"   - Merged dataset: {merged.shape[0]} rows, {merged.shape[1]} columns")

    # =============================================================================
    # Feature Definition
    # =============================================================================
    print("\n5. Defining feature categories...")

    # Define dimensional features
    dimension_bases = ['thickness', 'width', 'length',
                       'height', 'weight', 'inner_diameter', 'outer_diameter']
    dimension_cols = [c for c in merged.columns if any(
        c.startswith(base + '_') for base in dimension_bases)]
    print(f"   - Dimensional features found: {len(dimension_cols)}")

    # Define categorical features
    cate_features = ["coating", "finish", "surface_type",
                     "surface_protection", "form", "steel_grade", "application", "category"]
    existing_cate = [f for f in cate_features if f in merged.columns]
    print(
        f"   - Categorical features found: {len(existing_cate)} out of {len(cate_features)}")

    # Define grade properties
    grade_prop = ['hardness_min', 'hardness_max', 'a_min', 'a_max',
                  'rm_min', 'rm_max', 'rp02_min', 'rp02_max', 'c_min', 'c_max', 'mn_min',
                  'mn_max', 'si_min', 'si_max', 's_min', 's_max', 'p_min', 'p_max',
                  'cr_min', 'cr_max', 'ni_min', 'ni_max', 'mo_min', 'mo_max', 'v_min',
                  'v_max', 'al_min', 'al_max', 'ti_min', 'ti_max', 'nb_min', 'nb_max',
                  'b_min', 'b_max', 'n_min', 'n_max']
    existing_grade = [g for g in grade_prop if g in merged.columns]
    print(
        f"   - Grade properties found: {len(existing_grade)} out of {len(grade_prop)}")

    # =============================================================================
    # Similarity Calculation
    # =============================================================================
    print("\n6. Calculating similarity matrices...")

    # Calculate dimensional similarity
    print("   - Computing dimensional similarity (IoU)...")
    dim_sim = calculate_cross_similarity_dimensions(
        merged, dimension_cols, dimension_bases)
    print(
        f"     Dimensional similarity matrix: {dim_sim.shape}, max similarity: {dim_sim.max():.3f}")

    # Calculate categorical similarity
    print("   - Computing categorical similarity (one-hot encoding)...")
    cat_sim = calculate_similarity_cate_features(merged, cate_features)
    print(
        f"     Categorical similarity matrix: {cat_sim.shape}, max similarity: {cat_sim.max():.3f}")

    # Calculate grade properties similarity
    print("   - Computing grade properties similarity (cosine similarity)...")
    grade_sim = similarity_score_grade_prop(merged, grade_prop, threshold=0.5)
    print(
        f"     Grade properties similarity matrix: {grade_sim.shape}, max similarity: {grade_sim.max():.3f}")

    # Calculate weighted final similarity
    print("   - Computing weighted final similarity...")
    final_similarity = calculate_weighted_similarity(
        dim_sim, cat_sim, grade_sim,
        dim_weight=0.333, cat_weight=0.333, grade_weight=0.333
    )
    print(
        f"     Final similarity matrix: {final_similarity.shape}, max similarity: {final_similarity.max():.3f}")

    # =============================================================================
    # Results Generation
    # =============================================================================
    print("\n7. Generating similarity results...")

    # Get top 3 similar items for each material
    print("   - Finding top 3 similar items for each material...")
    top_3_similar = get_top_similar_items(
        final_similarity, merged,
        top_k=3, exclude_exact_match=True,
        save_csv=False
    )
    # Save results to CSV
    print("   - Saving results to CSV...")
    results_df = get_top_similar_items(
        final_similarity, merged,
        top_k=3, exclude_exact_match=True,
        save_csv=True,
        csv_filename='steel_similarity_results.csv'
    )

    # =============================================================================
    # Results Summary
    # =============================================================================
    print("\n8. Results Summary:")
    print(f"   - Total materials processed: {len(merged)}")
    print(f"   - Similarity recommendations generated: {len(results_df)}")
    print(
        f"   - Unique similarity scores: {len(results_df['similarity_score'].unique())}")
    print(
        f"   - Max similarity score: {results_df['similarity_score'].max():.4f}")
    print(
        f"   - Min similarity score: {results_df['similarity_score'].min():.4f}")
    print(
        f"   - Mean similarity score: {results_df['similarity_score'].mean():.4f}")

    # Show sample results
    print("\n9. Sample Results (first 5 materials):")
    sample_materials = list(top_3_similar.keys())[:5]
    for material_id in sample_materials:
        similar_data = top_3_similar[material_id]
        print(f"\n   Material ID {material_id} most similar to:")
        for sim_id, score in zip(similar_data['similar_ids'], similar_data['similarity_scores']):
            print(f"     - ID {sim_id}: {score:.4f}")

    # Identify highest similarity pairs
    print("\n10. Highest Similarity Pairs:")
    max_score = results_df['similarity_score'].max()
    max_pairs = results_df[results_df['similarity_score'] == max_score]
    print(
        f"   - Found {len(max_pairs)} pairs with maximum similarity score: {max_score:.4f}")

    for _, row in max_pairs.head(3).iterrows():
        print(
            f"     - {row['source_id']} ↔ {row['similar_id']} (score: {row['similarity_score']:.4f})")

    print("\nPipeline completed successfully!")
    print(f"Results saved to: steel_similarity_results.csv")

    return {
        'merged_data': merged,
        'similarity_matrix': final_similarity,
        'results': top_3_similar,
        'results_df': results_df
    }


def analyze_results(results_df):
    """
    Additional analysis function to examine the similarity results.

    Parameters:
    -----------
    results_df : pd.DataFrame
        DataFrame containing similarity results
    """
    print("\n" + "="*60)
    print("DETAILED RESULTS ANALYSIS")
    print("="*60)

    # Score distribution
    print("\nSimilarity Score Distribution:")
    print(results_df['similarity_score'].describe())

    # Score histogram
    bins = np.linspace(results_df['similarity_score'].min(
    ), results_df['similarity_score'].max(), 10)
    hist, bin_edges = np.histogram(results_df['similarity_score'], bins=bins)

    print("\nScore Histogram:")
    for i in range(len(hist)):
        print(f"  {bin_edges[i]:.3f} - {bin_edges[i+1]:.3f}: {hist[i]} pairs")

    # Top similarity scores
    print(f"\nTop 10 Highest Similarity Scores:")
    top_scores = results_df.nlargest(10, 'similarity_score')[
        ['source_id', 'similar_id', 'similarity_score']]
    for _, row in top_scores.iterrows():
        print(
            f"  {row['source_id']}  {row['similar_id']}: {row['similarity_score']:.4f}")
    print(f"\nlowest Similarity Scores:")
    top_scores = results_df.nsmallest(10, 'similarity_score')[
        ['source_id', 'similar_id', 'similarity_score']]
    for _, row in top_scores.iterrows():
        print(
            f"  {row['source_id']}  {row['similar_id']}: {row['similarity_score']:.4f}")


if __name__ == "__main__":
    try:
        # Run main pipeline
        pipeline_results = main()

        # Optional: Run detailed analysis
        if pipeline_results and 'results_df' in pipeline_results:
            analyze_results(pipeline_results['results_df'])

    except Exception as e:
        print(f"\nError running pipeline: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
