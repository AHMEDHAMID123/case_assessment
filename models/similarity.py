
import re

import numpy as np
import pandas as pd


def calculate_similarity_cate_features(df, cate_features):
    """
    Calculate similarity matrix for categorical features using one-hot encoding.
    """
    existing_features = [f for f in cate_features if f in df.columns]
    if not existing_features:
        n_points = len(df)
        return np.eye(n_points)

    cate_df = df[existing_features]
    num_cate_features = len(existing_features)

    one_hot_encoded = pd.get_dummies(cate_df, columns=existing_features)
    encoded_array = one_hot_encoded.values.astype('float')
    n_points = len(encoded_array)

    similarity_matrix = np.dot(
        encoded_array, encoded_array.T) / num_cate_features

    return similarity_matrix


def min_max_normalize(df):
    """Normalize numeric columns to 0-1 range - vectorized version"""
    df_normalized = df.copy()

    min_vals = df.min()
    max_vals = df.max()
    ranges = max_vals - min_vals

    valid_cols = ranges[ranges != 0].index
    df_normalized[valid_cols] = (
        df[valid_cols] - min_vals[valid_cols]) / ranges[valid_cols]

    return df_normalized


def similarity_score_grade_prop(df, grade_prop, threshold):
    """
    Calculate similarity matrix for grade properties using cosine similarity.
    """

    existing_grade_prop = [col for col in grade_prop if col in df.columns]
    if not existing_grade_prop:
        n_points = len(df)
        return np.eye(n_points)

    df_steel_grade = df[existing_grade_prop]

    nan_ratios = df_steel_grade.isnull().sum() / len(df_steel_grade)
    columns_to_keep = nan_ratios[nan_ratios <= threshold].index.tolist()

    if not columns_to_keep:
        n_points = len(df)
        return np.eye(n_points)

    df_steel_grade = df_steel_grade[columns_to_keep]
    df_steel_grade = min_max_normalize(df_steel_grade)

    data_array = df_steel_grade.values
    n_points = len(data_array)

    valid_mask = ~np.isnan(data_array)

    similarity_matrix = np.eye(n_points)

    for i in range(n_points):
        for j in range(i + 1, n_points):
            mutual_valid = valid_mask[i] & valid_mask[j]

            if mutual_valid.any():
                vec1 = data_array[i][mutual_valid]
                vec2 = data_array[j][mutual_valid]

                norm1 = np.linalg.norm(vec1)
                norm2 = np.linalg.norm(vec2)

                if norm1 > 0 and norm2 > 0:
                    similarity = np.dot(vec1, vec2) / (norm1 * norm2)
                    similarity_matrix[i, j] = similarity
                    similarity_matrix[j, i] = similarity
                else:
                    similarity_matrix[i, j] = 0.0
                    similarity_matrix[j, i] = 0.0
            else:
                similarity_matrix[i, j] = 0.0
                similarity_matrix[j, i] = 0.0

    return similarity_matrix


def calculate_cross_similarity_dimensions(df, dimension_cols, dimension_bases):
    """
    Calculate cross similarity for dimensional features using IoU (Intersection over Union).
    """
    valid_pairs = []
    for base in dimension_bases:
        min_col = base + '_min'
        max_col = base + '_max'
        if min_col in df.columns:
            max_col = max_col if max_col in df.columns else min_col
            valid_pairs.append((base, min_col, max_col))

    if not valid_pairs:
        n_points = len(df)
        return np.eye(n_points)

    n_points = len(df)
    similarity_matrix = np.eye(n_points)

    relevant_cols = list(set([min_col for _, min_col, _ in valid_pairs] +
                             [max_col for _, _, max_col in valid_pairs]))
    df_subset = df[relevant_cols].values
    col_to_idx = {col: i for i, col in enumerate(relevant_cols)}

    pair_indices = [(col_to_idx[min_col], col_to_idx[max_col])
                    for _, min_col, max_col in valid_pairs]

    for i in range(n_points):
        for j in range(i + 1, n_points):
            scores = []
            valid_comparisons = 0.0

            for min_idx, max_idx in pair_indices:

                min_i, max_i = df_subset[i, min_idx], df_subset[i, max_idx]
                min_j, max_j = df_subset[j, min_idx], df_subset[j, max_idx]

                if np.isnan(min_i) and not np.isnan(max_i):
                    min_i = max_i
                elif np.isnan(max_i) and not np.isnan(min_i):
                    max_i = min_i

                if np.isnan(min_j) and not np.isnan(max_j):
                    min_j = max_j
                elif np.isnan(max_j) and not np.isnan(min_j):
                    max_j = min_j

                if (np.isnan(min_i) and np.isnan(max_i)) or (np.isnan(min_j) and np.isnan(max_j)):
                    continue

                valid_comparisons += 1

                intersection_min = max(min_i, min_j)
                intersection_max = min(max_i, max_j)
                intersection_len = max(0, intersection_max - intersection_min)

                union_len = (max_i - min_i) + \
                    (max_j - min_j) - intersection_len

                if union_len == 0:
                    iou = 1.0 if intersection_len == 0 else 0.0
                else:
                    iou = intersection_len / union_len

                scores.append(iou)

            total_score = sum(
                scores)/valid_comparisons if valid_comparisons > 0.0 else 0.0
            similarity_matrix[i, j] = total_score
            similarity_matrix[j, i] = total_score

    return similarity_matrix


def calculate_weighted_similarity(dimension_sim_matrix, categorical_sim_matrix, grade_prop_sim_matrix,
                                  dim_weight=0.333, cat_weight=0.333, grade_weight=0.333):
    """
    Calculate weighted average of three similarity matrices.

    Parameters:
    -----------
    dimension_sim_matrix : numpy.ndarray
        Similarity matrix for dimensional features
    categorical_sim_matrix : numpy.ndarray
        Similarity matrix for categorical features
    grade_prop_sim_matrix : numpy.ndarray
        Similarity matrix for grade properties
    dim_weight : float, default=0.3
        Weight for dimensional similarity
    cat_weight : float, default=0.4
        Weight for categorical similarity
    grade_weight : float, default=0.3
        Weight for grade properties similarity

    Returns:
    --------
    numpy.ndarray
        Weighted average similarity matrix
    """
    # Ensure weights sum to 1
    total_weight = dim_weight + cat_weight + grade_weight
    if abs(total_weight - 1.0) > 1e-6:
        dim_weight /= total_weight
        cat_weight /= total_weight
        grade_weight /= total_weight

    # Check if all matrices have the same shape
    if not (dimension_sim_matrix.shape == categorical_sim_matrix.shape == grade_prop_sim_matrix.shape):
        raise ValueError("All similarity matrices must have the same shape")

    # Calculate weighted average
    weighted_similarity = (dim_weight * dimension_sim_matrix +
                           cat_weight * categorical_sim_matrix +
                           grade_weight * grade_prop_sim_matrix)

    return weighted_similarity.round(decimals=3)


def get_top_similar_items(similarity_matrix, df, top_k=3, exclude_exact_match=True,  save_csv=False, csv_filename=None):
    """
    """
    n_rows = similarity_matrix.shape[0]
    results = []

    for i in range(n_rows):
        # Get similarity scores for row i (excluding self-similarity)
        similarities = similarity_matrix[i].copy()
        similarities[i] = -1
        if similarities.max() == 1.0 and exclude_exact_match:
            idx = np.argwhere(similarities == 1.0)
            similarities[idx] = -1

        # Get indices of top K most similar items
        top_indices = np.argsort(
            similarities)[-top_k:][::-1]  # Sort descending

        # Get the corresponding IDs
        current_id = df.iloc[i]['id']

        for rank, idx in enumerate(top_indices, 1):
            similar_id = df.iloc[idx]['id']
            similarity_score = similarities[idx]

            results.append({
                'source_id': current_id,
                'similar_id': similar_id,
                'similarity_score': similarity_score,
                'rank': rank
            })

    if save_csv:
        # Convert to DataFrame for CSV output
        results_df = pd.DataFrame(results)

        # Set filename
        if csv_filename is None:
            csv_filename = f'top_{top_k}.csv'

        # Save to CSV
        results_df.to_csv(csv_filename, index=False)
        print(f"Results saved to {csv_filename}")

        return results_df
    else:
        # Return as dictionary (original format)
        top_similar = {}
        for result in results:
            source_id = result['source_id']
            if source_id not in top_similar:
                top_similar[source_id] = {
                    'similar_ids': [],
                    'similarity_scores': []
                }
            top_similar[source_id]['similar_ids'].append(result['similar_id'])
            top_similar[source_id]['similarity_scores'].append(
                result['similarity_score'])

        return top_similar
