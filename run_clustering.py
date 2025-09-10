import os
import sys

import numpy as np
import pandas as pd

from data.preprocess import DataProcessorRFO, DataProcessorRP
from models.clustering import KNNClustering


def clustering_df(df, indices, distances):
    results = []

    for i, neighbor_indices in enumerate(indices):
        source_id = df.iloc[i]['id']

        for j, neighbor_idx in enumerate(neighbor_indices):
            if neighbor_idx == i:
                continue

            similar_id = df.iloc[neighbor_idx]['id']
            distance = distances[i][j]
            rank = j + 1 if neighbor_idx != i else j

            results.append({
                "source_id": source_id,
                "similar_id": similar_id,
                "distance": distance,
                "rank": rank
            })

    return pd.DataFrame(results)


def main():
    """
    Main pipeline function for KNN clustering analysis.
    """
    print("Starting Steel Data KNN Clustering Pipeline")
    print("=" * 60)
    print("\n1. Loading data...")

    # Load RFQ data
    rfq_path = "/workspace/resources/resources/task_2/rfq.csv"
    if not os.path.exists(rfq_path):
        print(f"Error: RFQ file not found at {rfq_path}")
        return None

    rfq = pd.read_csv(rfq_path)
    # Load reference properties
    ref_path = "/workspace/resources/resources/task_2/reference_properties.tsv"
    if not os.path.exists(ref_path):
        print(f"Error: Reference properties file not found at {ref_path}")
        return None

    reference_properties = pd.read_csv(ref_path, delimiter="\t")

    # =============================================================================
    # Data Processing
    # =============================================================================
    print("\n2. Processing reference properties data")
    rp_processor = DataProcessorRP()
    df_processed = rp_processor.process_data(reference_properties.copy())
    print("\n3. Processing RFQ data")
    rfq_processor = DataProcessorRFO()
    rfq_processed = rfq_processor.process_data(rfq.copy())
    print(
        f"   - RFQ data processed: {rfq_processed.shape[0]} rows, {rfq_processed.shape[1]} columns")

    # =============================================================================
    # Data Merging
    # =============================================================================
    print("\n4. Merging datasets")

    merged = rfq_processed.merge(
        df_processed.drop_duplicates(subset=["steel_grade", "grade_suffix"]),
        how="left",
        left_on=["steel_grade", "grade_suffix"],
        right_on=["steel_grade", "grade_suffix"]
    )

    # Clean merged data
    merged = merged.dropna(axis=1, how='all')
    merged = merged.dropna(axis=0, how='all')
    merged = merged[~merged['id'].isna()]

    # Remove rows with only ID values
    if 'id' in merged.columns:
        non_id_columns = [col for col in merged.columns if col != 'id']
        non_null_counts = merged[non_id_columns].notna().sum(axis=1)
        merged = merged[non_null_counts > 0]
    if len(merged) == 0:
        print("Error: No data remaining after merge and cleanup")
        return None

    # =============================================================================
    # Feature Definition and Preparation
    # =============================================================================
    print("\n5. Defining feature categories")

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
    # Prepare feature dataframes
    if existing_cate:
        cate_df = merged[existing_cate].copy()
        cate_df = pd.get_dummies(cate_df, columns=existing_cate)
    else:
        cate_df = pd.DataFrame(index=merged.index)

    if dimension_cols:
        dim_df = merged[dimension_cols].copy()
        dim_df = dim_df.fillna(dim_df.median())
    else:
        dim_df = pd.DataFrame(index=merged.index)

    if existing_grade:
        grade_prop_df = merged[existing_grade].copy()
        grade_prop_df = grade_prop_df.fillna(grade_prop_df.median())
    else:
        grade_prop_df = pd.DataFrame(index=merged.index)

    if cate_df.empty and dim_df.empty and grade_prop_df.empty:
        print("Error: No valid features found for clustering")
        return None

    # =============================================================================
    # KNN Clustering
    # =============================================================================
    print("\n6. Fitting KNN clustering model")

    try:
        # 4 to get 3 neighbors (excluding self)
        knn_classifier = KNNClustering(n_neighbors=4)
        knn_classifier.fit(cate_df, dim_df, grade_prop_df)

        # Combine features for neighbor finding
        combined_df = pd.concat([cate_df, dim_df, grade_prop_df], axis=1)

        # Get neighbors - need to pass the combined features, not just the model
        distances, indices = knn_classifier.get_neighbors(combined_df)

        # Convert results to structured format
        results_df = clustering_df(merged, indices, distances)
        output_file = "/workspace/knn_clustering_results.csv"
        results_df.to_csv(output_file, index=False)
        print(f"   - Results saved to: {output_file}")

        return results_df

    except Exception as e:
        print(f"Error during KNN clustering: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def analyze_results(results_df):
    """
    Additional analysis function to examine the clustering results.

    Parameters:
    -----------
    results_df : pd.DataFrame
        DataFrame containing clustering results
    """
    print("\n" + "="*60)
    print("DETAILED RESULTS ANALYSIS")
    print("="*60)

    # Basic statistics
    print(f"\nBasic Statistics:")
    print(f"   - Total relationships: {len(results_df)}")
    print(f"   - Unique source items: {results_df['source_id'].nunique()}")
    print(f"   - Unique similar items: {results_df['similar_id'].nunique()}")

    # Distance distribution
    print(f"\nDistance Distribution:")
    print(results_df['distance'].describe())

    # Distance histogram
    bins = np.linspace(results_df['distance'].min(),
                       results_df['distance'].max(), 10)
    hist, bin_edges = np.histogram(results_df['distance'], bins=bins)

    print(f"\nDistance Histogram:")
    for i in range(len(hist)):
        print(f"  {bin_edges[i]:.3f} - {bin_edges[i+1]:.3f}: {hist[i]} pairs")

    # Top similarity scores (smallest distances)
    print(f"\nTop 10 Most Similar Pairs (smallest distances):")
    top_similar = results_df.nsmallest(10, 'distance')[
        ['source_id', 'similar_id', 'distance', 'rank']]
    for _, row in top_similar.iterrows():
        print(
            f"  {row['source_id']} → {row['similar_id']}: distance={row['distance']:.4f} (rank {row['rank']})")

    # Least similar pairs (largest distances)
    print(f"\nTop 10 Least Similar Pairs (largest distances):")
    least_similar = results_df.nlargest(
        10, 'distance')[['source_id', 'similar_id', 'distance', 'rank']]
    for _, row in least_similar.iterrows():
        print(
            f"  {row['source_id']} → {row['similar_id']}: distance={row['distance']:.4f} (rank {row['rank']})")


if __name__ == "__main__":
    try:
        # Run main pipeline
        print("Starting KNN Clustering Pipeline...")
        pipeline_results = main()

        # Optional: Run detailed analysis
        if pipeline_results is not None and len(pipeline_results) > 0:
            analyze_results(pipeline_results)
            print("\nPipeline completed successfully!")
        else:
            print("\nPipeline failed - no results generated")
            sys.exit(1)

    except Exception as e:
        print(f"\nError running pipeline: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
