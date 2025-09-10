from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import adjusted_rand_score

from data.preprocess import DataProcessorRFO, DataProcessorRP
from models.similarity import *


class SimilarityAblationAnalyzer:
    """
    Comprehensive ablation analysis for multi-modal similarity calculations.
    """

    def __init__(self, df, dimension_cols, dimension_bases, cate_features, grade_prop,
                 dimension_sim_func, categorical_sim_func, grade_sim_func,
                 weighted_sim_func, top_k_func, threshold=0.5):
        """
        Initialize the ablation analyzer.

        """
        self.df = df
        self.dimension_cols = dimension_cols
        self.dimension_bases = dimension_bases
        self.cate_features = cate_features
        self.grade_prop = grade_prop
        self.threshold = threshold

        # Store function references
        self.dimension_sim_func = dimension_sim_func
        self.categorical_sim_func = categorical_sim_func
        self.grade_sim_func = grade_sim_func
        self.weighted_sim_func = weighted_sim_func
        self.top_k_func = top_k_func

        # Store baseline results
        self.baseline_results = None
        self.ablation_results = {}

    def calculate_baseline(self, dim_weight=0.333, cat_weight=0.333, grade_weight=0.333, top_k=3):
        """Calculate baseline similarity with all features."""
        print("Calculating baseline similarity (all features)")

        dim_sim = self.dimension_sim_func(
            self.df, self.dimension_cols, self.dimension_bases)
        cat_sim = self.categorical_sim_func(self.df, self.cate_features)
        grade_sim = self.grade_sim_func(
            self.df, self.grade_prop, self.threshold)

        final_sim = self.weighted_sim_func(dim_sim, cat_sim, grade_sim,
                                           dim_weight, cat_weight, grade_weight)

        top_k_results = self.top_k_func(final_sim, self.df, top_k=top_k,
                                        save_csv=False, exclude_exact_match=True)

        self.baseline_results = {
            'similarity_matrix': final_sim,
            'top_k_results': top_k_results,
            'individual_matrices': {
                'dimensional': dim_sim,
                'categorical': cat_sim,
                'grade_properties': grade_sim
            },
            'weights': {'dim': dim_weight, 'cat': cat_weight, 'grade': grade_weight},
            'config': 'baseline_all_features'
        }

        return self.baseline_results

    def feature_group_ablation(self, top_k=3):
        """
        Perform ablation by removing each feature group one at a time.
        """
        print("\nPerforming feature group ablation analysis")

        if self.baseline_results is None:
            self.calculate_baseline(top_k=top_k)

        ablation_configs = [
            {'name': 'no_dimensional', 'exclude': 'dimensional',
                'weights': (0.0, 0.5, 0.5)},
            {'name': 'no_categorical', 'exclude': 'categorical',
                'weights': (0.5, 0.0, 0.5)},
            {'name': 'no_grade_properties', 'exclude': 'grade_properties',
                'weights': (0.5, 0.5, 0.0)},
            {'name': 'dimensional_only', 'include': 'dimensional',
                'weights': (1.0, 0.0, 0.0)},
            {'name': 'categorical_only', 'include': 'categorical',
                'weights': (0.0, 1.0, 0.0)},
            {'name': 'grade_properties_only',
                'include': 'grade_properties', 'weights': (0.0, 0.0, 1.0)},
        ]

        for config in ablation_configs:
            print(f"  Testing configuration: {config['name']}")

            # Get weights
            dim_weight, cat_weight, grade_weight = config['weights']

            # Use baseline matrices but with adjusted weights
            final_sim = self.weighted_sim_func(
                self.baseline_results['individual_matrices']['dimensional'],
                self.baseline_results['individual_matrices']['categorical'],
                self.baseline_results['individual_matrices']['grade_properties'],
                dim_weight, cat_weight, grade_weight
            )

            # Get top-k results
            top_k_results = self.top_k_func(final_sim, self.df, top_k=top_k,
                                            save_csv=False, exclude_exact_match=True)

            self.ablation_results[config['name']] = {
                'similarity_matrix': final_sim,
                'top_k_results': top_k_results,
                'weights': {'dim': dim_weight, 'cat': cat_weight, 'grade': grade_weight},
                'config': config['name']
            }

    def compare_similarity_distributions(self, save_plots=True):
        """
        Compare similarity score distributions across different configurations.
        """
        print("\nAnalyzing similarity score distributions...")

        if not self.baseline_results:
            raise ValueError("Run calculate_baseline() first")

        # Collect similarity scores from all configurations
        all_configs = {'baseline': self.baseline_results}
        all_configs.update(self.ablation_results)

        distributions = {}
        for config_name, results in all_configs.items():
            sim_matrix = results['similarity_matrix']
            # Get upper triangle (excluding diagonal) for unique pairs
            triu_indices = np.triu_indices(sim_matrix.shape[0], k=1)
            similarity_scores = sim_matrix[triu_indices]
            distributions[config_name] = similarity_scores

        # Calculate statistics
        stats_df = pd.DataFrame({
            'config': [],
            'mean': [],
            'std': [],
            'min': [],
            'max': [],
            'median': [],
            'q75': [],
            'q25': []
        })

        for config_name, scores in distributions.items():
            stats_df = pd.concat([stats_df, pd.DataFrame({
                'config': [config_name],
                'mean': [np.mean(scores)],
                'std': [np.std(scores)],
                'min': [np.min(scores)],
                'max': [np.max(scores)],
                'median': [np.median(scores)],
                'q75': [np.percentile(scores, 75)],
                'q25': [np.percentile(scores, 25)]
            })], ignore_index=True)

        if save_plots:
            # Create distribution plots
            plt.figure(figsize=(15, 10))

            # Plot 1: Box plots
            plt.subplot(2, 2, 1)
            feature_group_configs = [k for k in distributions.keys() if k in
                                     ['baseline', 'no_dimensional', 'no_categorical', 'no_grade_properties',
                                      'dimensional_only', 'categorical_only', 'grade_properties_only']]

            box_data = [distributions[config]
                        for config in feature_group_configs]
            plt.boxplot(box_data, labels=[config.replace(
                '_', '\n') for config in feature_group_configs])
            plt.xticks(rotation=45)
            plt.title('Similarity Score Distributions by Feature Group')
            plt.ylabel('Similarity Score')

            # Plot 2: Histograms for main configurations
            plt.subplot(2, 2, 2)
            for config in ['baseline', 'dimensional_only', 'categorical_only', 'grade_properties_only']:
                if config in distributions:
                    plt.hist(distributions[config],
                             alpha=0.6, label=config, bins=30)
            plt.xlabel('Similarity Score')
            plt.ylabel('Frequency')
            plt.title('Similarity Score Histograms')
            plt.legend()

            # Plot 3: Mean similarity by configuration type
            plt.subplot(2, 2, 3)
            feature_configs = stats_df[stats_df['config'].isin(
                feature_group_configs)]
            plt.bar(range(len(feature_configs)), feature_configs['mean'])
            plt.xticks(range(len(feature_configs)),
                       feature_configs['config'], rotation=45)
            plt.title('Mean Similarity Score by Configuration')
            plt.ylabel('Mean Similarity Score')

            # Plot 4: Standard deviation comparison
            plt.subplot(2, 2, 4)
            plt.bar(range(len(feature_configs)), feature_configs['std'])
            plt.xticks(range(len(feature_configs)),
                       feature_configs['config'], rotation=45)
            plt.title('Similarity Score Standard Deviation')
            plt.ylabel('Standard Deviation')

            plt.tight_layout()
            plt.savefig('/workspace/ablation_similarity_distributions.png',
                        dpi=300, bbox_inches='tight')
            print("  Distribution plots saved to: ablation_similarity_distributions.png")

        return stats_df, distributions

    def calculate_ranking_stability(self, top_k=3):
        """
        Calculate how stable the top-k rankings are across different configurations.
        """
        print("\nAnalyzing ranking stability")

        if not self.baseline_results:
            raise ValueError("Run baseline calculation first")

        # Get baseline rankings
        baseline_rankings = self._extract_rankings(
            self.baseline_results['top_k_results'])

        stability_metrics = {}
        all_configs = dict(self.ablation_results)

        for config_name, results in all_configs.items():
            if 'top_k_results' not in results:
                continue

            config_rankings = self._extract_rankings(results['top_k_results'])

            # Calculate ranking correlation metrics
            correlations = []
            jaccard_similarities = []

            for source_id in baseline_rankings:
                if source_id not in config_rankings:
                    continue

                baseline_ranks = baseline_rankings[source_id]
                config_ranks = config_rankings[source_id]

                # Spearman rank correlation
                if len(baseline_ranks) > 1 and len(config_ranks) > 1:
                    try:
                        corr, _ = spearmanr(baseline_ranks, config_ranks)
                        if not np.isnan(corr):
                            correlations.append(corr)
                    except:
                        pass

                # Jaccard similarity for top-k sets
                baseline_set = set(baseline_ranks)
                config_set = set(config_ranks)
                jaccard = len(baseline_set.intersection(config_set)
                              ) / len(baseline_set.union(config_set))
                jaccard_similarities.append(jaccard)

            stability_metrics[config_name] = {
                'mean_rank_correlation': np.mean(correlations) if correlations else 0,
                'mean_jaccard_similarity': np.mean(jaccard_similarities) if jaccard_similarities else 0,
                'std_rank_correlation': np.std(correlations) if correlations else 0,
                'std_jaccard_similarity': np.std(jaccard_similarities) if jaccard_similarities else 0
            }

        # Create stability DataFrame
        stability_df = pd.DataFrame.from_dict(
            stability_metrics, orient='index')
        stability_df = stability_df.sort_values(
            'mean_jaccard_similarity', ascending=False)

        return stability_df

    def _extract_rankings(self, top_k_results):
        """Helper function to extract rankings from top-k results."""
        rankings = {}
        for source_id, data in top_k_results.items():
            rankings[source_id] = data['similar_ids']
        return rankings

    def generate_ablation_report(self, save_csv=True):
        """
        Generate comprehensive ablation analysis report.
        """
        print("\nGenerating comprehensive ablation report...")

        if not self.baseline_results:
            self.calculate_baseline()

        if not self.ablation_results:
            self.feature_group_ablation()

        # 1. Similarity distribution analysis
        stats_df, distributions = self.compare_similarity_distributions()

        # 2. Ranking stability analysis
        stability_df = self.calculate_ranking_stability()

        # 3. Feature importance analysis
        feature_importance = self._calculate_feature_importance()

        # 4. Generate summary report
        report = {
            'similarity_statistics': stats_df,
            'ranking_stability': stability_df,
            'feature_importance': feature_importance,
            'configurations_tested': len(self.ablation_results) + 1,
            'baseline_config': self.baseline_results['weights']
        }

        if save_csv:
            stats_df.to_csv(
                '/workspace/ablation_similarity_stats.csv', index=False)
            stability_df.to_csv(
                '/workspace/ablation_ranking_stability.csv', index=True)
            print(
                "  Reports saved to: ablation_similarity_stats.csv, ablation_ranking_stability.csv")

        # Print summary
        self._print_ablation_summary(
            stats_df, stability_df, feature_importance)

        return report

    def _calculate_feature_importance(self):
        """Calculate relative importance of each feature group."""
        baseline_mean = np.mean(self.baseline_results['similarity_matrix'][np.triu_indices(
            self.baseline_results['similarity_matrix'].shape[0], k=1)])

        importance = {}

        # Check individual feature group contributions
        for feature_type in ['dimensional_only', 'categorical_only', 'grade_properties_only']:
            if feature_type in self.ablation_results:
                config_mean = np.mean(self.ablation_results[feature_type]['similarity_matrix'][
                    np.triu_indices(self.ablation_results[feature_type]['similarity_matrix'].shape[0], k=1)])
                importance[feature_type] = config_mean

        # Check feature removal impact
        for feature_type in ['no_dimensional', 'no_categorical', 'no_grade_properties']:
            if feature_type in self.ablation_results:
                config_mean = np.mean(self.ablation_results[feature_type]['similarity_matrix'][
                    np.triu_indices(self.ablation_results[feature_type]['similarity_matrix'].shape[0], k=1)])
                # Importance is the drop in similarity when removed
                importance[f"{feature_type}_impact"] = baseline_mean - config_mean

        return importance

    def _print_ablation_summary(self, stats_df, stability_df, feature_importance):
        """Print a comprehensive summary of ablation results."""
        print("\n" + "="*80)
        print("ABLATION ANALYSIS SUMMARY")
        print("="*80)

        # Baseline performance
        baseline_stats = stats_df[stats_df['config'] == 'baseline'].iloc[0]
        print(f"\nBaseline Performance:")
        print(f"  Mean similarity: {baseline_stats['mean']:.4f}")
        print(f"  Std similarity: {baseline_stats['std']:.4f}")
        print(f"  Median similarity: {baseline_stats['median']:.4f}")

        # Feature group analysis
        print(f"\nFeature Group Analysis:")
        feature_configs = ['dimensional_only',
                           'categorical_only', 'grade_properties_only']
        for config in feature_configs:
            if config in stats_df['config'].values:
                config_stats = stats_df[stats_df['config'] == config].iloc[0]
                print(
                    f"  {config.replace('_', ' ').title()}: mean={config_stats['mean']:.4f}, std={config_stats['std']:.4f}")

        # Most stable configurations
        print(f"\nMost Stable Configurations (by Jaccard similarity):")
        for i, (config, row) in enumerate(stability_df.head(3).iterrows()):
            print(
                f"  {i+1}. {config}: Jaccard={row['mean_jaccard_similarity']:.4f}, Rank_corr={row['mean_rank_correlation']:.4f}")

        # Feature importance
        if feature_importance:
            print(f"\nFeature Importance (individual contributions):")
            for feature, importance in feature_importance.items():
                if 'only' in feature:
                    print(
                        f"  {feature.replace('_only', '').title()}: {importance:.4f}")

        print("\n" + "="*80)


# Usage example and testing function
def run_ablation_analysis_example():
    """
    Example usage of the ablation analyzer.
    """
    print("Running ablation analysis example...")

    # Load and process data
    rfq = pd.read_csv("/workspace/resources/resources/task_2/rfq.csv")
    reference_properties = pd.read_csv(
        "/workspace/resources/resources/task_2/reference_properties.tsv", delimiter="\t")

    # Process data (simplified version)
    rp_processor = DataProcessorRP()
    df_processed = rp_processor.process_data(reference_properties.copy())

    rfq_processor = DataProcessorRFO()
    rfq_processed = rfq_processor.process_data(rfq.copy())

    # Merge datasets
    merged = rfq_processed.merge(df_processed, how="left",
                                 left_on=["steel_grade", "grade_suffix"],
                                 right_on=["steel_grade", "grade_suffix"])

    # Clean data
    merged = merged.dropna(axis=1, how='all').dropna(axis=0, how='all')

    # Define feature groups
    dimension_bases = ['thickness', 'width', 'length',
                       'height', 'weight', 'inner_diameter', 'outer_diameter']
    dimension_cols = [c for c in merged.columns if any(
        c.startswith(base + '_') for base in dimension_bases)]
    cate_features = ["coating", "finish", "surface_type",
                     "surface_protection", "form", "steel_grade", "application", "category"]
    grade_prop = ['hardness_min', 'hardness_max', 'a_min', 'a_max', 'rm_min', 'rm_max', 'rp02_min', 'rp02_max',
                  'c_min', 'c_max', 'mn_min', 'mn_max', 'si_min', 'si_max', 's_min', 's_max', 'p_min', 'p_max',
                  'cr_min', 'cr_max', 'ni_min', 'ni_max', 'mo_min', 'mo_max', 'v_min', 'v_max', 'al_min', 'al_max',
                  'ti_min', 'ti_max', 'nb_min', 'nb_max', 'b_min', 'b_max', 'n_min', 'n_max']

    analyzer = SimilarityAblationAnalyzer(
        df=merged,
        dimension_cols=dimension_cols,
        dimension_bases=dimension_bases,
        cate_features=cate_features,
        grade_prop=grade_prop,
        dimension_sim_func=calculate_cross_similarity_dimensions,
        categorical_sim_func=calculate_similarity_cate_features,
        grade_sim_func=similarity_score_grade_prop,
        weighted_sim_func=calculate_weighted_similarity,
        top_k_func=get_top_similar_items
    )

    report = analyzer.generate_ablation_report(save_csv=True)

    return analyzer, report


if __name__ == "__main__":
    # Test the ablation analyzer
    analyzer, report = run_ablation_analysis_example()
    print("Ablation analysis completed successfully!")
