import pandas as pd
from sklearn.neighbors import KNeighborsClassifier


class KNNClustering:
    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors
        self.model = KNeighborsClassifier(n_neighbors=self.n_neighbors)

    def fit(self, cate_df, dim_df, steel_prop_df):
        combined_df = pd.concat([cate_df, dim_df, steel_prop_df], axis=1)
        self.model.fit(combined_df)

    def predict(self, new_data):
        return self.model.predict(new_data)

    def get_neighbors(self, new_data):
        distances, indices = self.model.kneighbors(new_data)
        return distances, indices

    def clustering_df(self, df, indices, distances):
        """
        Convert KNN results to a structured DataFrame.

        Parameters:
        -----------
        df : pd.DataFrame
            Original dataframe with 'id' column
        indices : np.ndarray
            Array of neighbor indices from KNN
        distances : np.ndarray
            Array of distances from KNN

        Returns:
        --------
        pd.DataFrame
            DataFrame with columns: source_id, similar_id, distance, rank
        """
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
