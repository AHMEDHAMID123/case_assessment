"""
Steel Data Processing Module

This module contains a DataProcessor class for parsing and preprocessing steel material data,
including hardness, impact toughness, mechanical properties, chemical composition,
and material grades.
"""

import re

import numpy as np
import pandas as pd


class DataProcessorRP:
    """
    A class to handle preprocessing of steel material data.

    This class provides methods to parse and transform various steel properties
    including hardness, impact toughness, strength values, elongation,
    chemical elements, and steel grades.
    """

    def __init__(self):
        """Initialize the DataProcessor with default element list."""
        self.elements = [
            "Carbon (C)",
            "Manganese (Mn)",
            "Silicon (Si)",
            "Sulfur (S)",
            "Phosphorus (P)",
            "Chromium (Cr)",
            "Nickel (Ni)",
            "Molybdenum (Mo)",
            "Vanadium (V)",
            "Tungsten (W)",
            "Cobalt (Co)",
            "Copper (Cu)",
            "Aluminum (Al)",
            "Titanium (Ti)",
            "Niobium (Nb)",
            "Boron (B)",
            "Nitrogen (N)"
        ]

    # =============================================================================
    # PARSING METHODS
    # =============================================================================

    def parse_hardness(self, value):
        """Parse hardness values and extract scale, min, and max values."""
        if pd.isna(value) or not str(value).strip():
            return pd.Series([np.nan, np.nan, np.nan])

        if re.search(r"(HB|HRC|HV)", value):
            scale = re.search(r"(HB|HRC|HV)", value).group(1)
        pattern = r'[<=≤≥>=]\s*(\d+)'

        if re.match(pattern, value):
            min_val = 0.0
            max_val = re.match(pattern, value).group(1)
            return pd.Series([scale, float(min_val), float(max_val)])

        elif re.match(r"(\d+)-(\d+)", value):
            pattern = r"(\d+)-(\d+)"
            min_val = re.match(pattern, value).group(1)
            max_val = re.match(pattern, value).group(2)
            return pd.Series([scale, float(min_val), float(max_val)])

        elif re.match(r"(\d+)", value):
            min_val = value
            max_val = value
            return pd.Series([scale, float(min_val), float(max_val)])

    def parse_impact(self, value):
        """Parse impact toughness values and extract energy and temperature."""
        if pd.isna(value):
            return pd.Series([np.nan, np.nan])

        match = re.search(r"(≥?\d+)\s*J\s*at\s*([-+]?\d+)°C", value)
        if match:
            if '≥' in match.group(1):
                energy = float(match.group(1)[1:])
            else:
                energy = float(match.group(1))   # e.g. "27" or "≥35"
            temp = float(match.group(2))  # integer temperature
            return pd.Series([energy, temp])
        return pd.Series([np.nan, np.nan])

    def parse_ranges(self, value):
        """Parse range values and extract min, mid, and max values."""
        if pd.isna(value):
            return pd.Series([np.nan, np.nan, np.nan])

        pattern = r'([\dA-Za-z×\.]+)-([\dA-Za-z×\.]+)'
        if re.match(pattern, value):
            min_val = re.match(pattern, value).group(1)
            max_val = re.match(pattern, value).group(2)
            try:
                mid = (float(min_val) + float(max_val))/2.0
            except:
                mid = np.nan
            return pd.Series([min_val, mid, max_val])

        elif re.match(r"(\d+(?:\.\d+)?)", value):
            pattern = r"(\d+(?:\.\d+)?)"
            min_val = re.match(pattern, value).group(1)
            max_val = re.match(pattern, value).group(1)
            mid = (float(min_val) + float(max_val)) / 2.0
            return pd.Series([float(min_val), mid, float(max_val)])

        elif re.match(r'[<=≤≥>=]\s*(\d+(?:\.\d+)?)', value):
            pattern = r'[<=≤≥>=]\s*(\d+(?:\.\d+)?)'
            if "≤" in value or "<" in value:
                min_val = 0.0
                max_val = re.match(pattern, value).group(1)
                mid = max_val
            else:
                min_val = re.match(pattern, value).group(1)
                max_val = np.inf
                mid = min_val
            return pd.Series([float(min_val), float(mid), float(max_val)])
        else:
            return pd.Series([np.nan, np.nan, np.nan])

    def parse_materials(self, value):
        """Parse material/grade values and extract steel grade and suffix."""
        if pd.isna(value):
            return pd.Series([np.nan, np.nan])

        parts = re.split(r'[ +\-]', value)
        steel_grade = parts[0].upper()
        suffix = np.nan
        if len(parts) > 1:
            suffix = parts[1].upper()

        return pd.Series([steel_grade, suffix])

    # =============================================================================
    # DATA TRANSFORMATION METHODS
    # =============================================================================

    def hardness_score(self, df):
        """Transform hardness data by parsing and extracting scale, min, and max values."""
        df[["hardness_scale", "hardness_min", "hardness_max"]
           ] = df["Hardness (HB, HV, HRC)"].apply(self.parse_hardness)
        df = df.drop(["Hardness (HB, HV, HRC)"], axis=1)
        return df

    def toughness_score(self, df):
        """Transform impact toughness data by parsing energy and temperature values."""
        df[["Impact toughness (Charpy V-notch) (J)", "Impact toughness (Charpy V-notch) Temperature celisus"]
           ] = df["Impact toughness (Charpy V-notch)"].apply(self.parse_impact)
        df = df.drop(["Impact toughness (Charpy V-notch)"], axis=1)
        return df

    def strength_values(self, df):
        """Transform strength data by parsing tensile and yield strength ranges."""
        df[["RM_min", "RM_value", "RM_max"]
           ] = df["Tensile strength (Rm)"].apply(self.parse_ranges)
        df[["Rp02_min", "Rp02_value", "Rp02_max"]
           ] = df["Yield strength (Re or Rp0.2)"].apply(self.parse_ranges)
        df = df.drop(["Tensile strength (Rm)",
                     "Yield strength (Re or Rp0.2)"], axis=1)
        return df

    def elongation_values(self, df):
        """Transform elongation data by parsing percentage ranges."""
        df[["A_min", "A_value", "A_max"]
           ] = df["Elongation (A%)"].apply(self.parse_ranges)
        df = df.drop(["Elongation (A%)"], axis=1)
        return df

    def elements_range(self, df):
        """Transform chemical composition data by parsing element percentage ranges."""
        for column in df.columns:
            if column in self.elements:
                match = re.search(r'\((.*?)\)', column)
                if match:
                    element = match.group(1)
                    df[[element + "_min", element + "_value", element +
                        "_max"]] = df[column].apply(self.parse_ranges)
                df = df.drop([column], axis=1)
        return df

    def normalize_steel_grade(self, df):
        """Normalize steel grade data by parsing grade and suffix information."""
        df[["steel_grade", "grade_suffix"]
           ] = df["Grade/Material"].apply(self.parse_materials)
        df = df.drop(["Grade/Material"], axis=1)
        return df

    # =============================================================================
    # UTILITY METHODS
    # =============================================================================

    def to_snake_case(self, col):
        """Convert column names to snake_case format."""
        col = re.sub(r'[^\w\s/]', '', col)
        col = col.replace('/', ' ')
        col = col.replace('(', '').replace(')', '')
        col = col.replace(' ', '_')
        return col.lower()

    def detect_type(self, value):
        """Detect the appropriate data type for a value."""
        pattern_float = r'^-?\d+(?:\.\d+)?$'
        value_str = str(value).strip()
        if value_str.lower() in ['inf', '-inf']:
            return float
        if re.match(pattern_float, value_str):
            return float
        else:
            return str

    def set_columns_types(self, dataframe):
        """Set appropriate data types for all columns in the dataframe."""
        for column in dataframe.columns:
            values = dataframe[column].dropna()
            if values.empty:
                continue

            dtype = self.detect_type(values.iloc[0])
            try:
                dataframe[column] = dataframe[column].astype(dtype)
            except Exception as e:
                print(f"Error converting column {column}: {e}")

        return dataframe

    def clean_nans(self, dataframe):
        """Convert string representations of NaN to actual NaN values in object columns."""
        for column in dataframe.columns:
            if dataframe[column].dtype == 'object':
                # Replace various string representations of NaN with actual NaN
                dataframe[column] = dataframe[column].replace({
                    'nan': np.nan,
                    'NaN': np.nan,
                    'NAN': np.nan,
                    'null': np.nan,
                    'NULL': np.nan,
                    'None': np.nan,
                    'NONE': np.nan,
                    '': np.nan,
                    ' ': np.nan,
                    'n/a': np.nan,
                    'N/A': np.nan,
                    'na': np.nan,
                    'NA': np.nan,
                    "none": np.nan
                })

        return dataframe
    # =============================================================================
    # MAIN PROCESSING PIPELINE
    # =============================================================================

    def process_data(self, df):
        """
        Main processing pipeline for steel data.

        Args:
            df (pd.DataFrame): Raw steel data dataframe

        Returns:
            pd.DataFrame: Processed steel data dataframe
        """
        # Apply all transformations
        df = self.clean_nans(df)
        df = self.hardness_score(df)
        df = self.toughness_score(df)
        df = self.elongation_values(df)
        df = self.strength_values(df)
        df = self.elements_range(df)
        df = self.normalize_steel_grade(df)

        # Set column types and convert to snake_case
        df.columns = [self.to_snake_case(col) for col in df.columns]

        # handle corner cases
        c_value = df.loc[df["ti_min"] == "5×C", "c_min"]
        df.loc[df["ti_min"] == "5×C", "ti_min"] = 5 * c_value.astype(float)
        df = df.drop(["coating", "nb__v__ti_others"], axis=1)
        df = df.dropna(how='all', axis=1)
        df = df.dropna(how='all', axis=0)
        df = df.drop_duplicates(subset=['steel_grade', 'grade_suffix'])
        df = self.set_columns_types(df)
        return df


# =============================================================================
# CONVENIENCE FUNCTIONS FOR BACKWARD COMPATIBILITY
# =============================================================================

def create_processor():
    """Create and return a DataProcessor instance."""
    return DataProcessorRP()


def process_steel_data(df):
    """
    Convenience function to process steel data using default processor.

    Args:
        df (pd.DataFrame): Raw steel data dataframe

    Returns:
        pd.DataFrame: Processed steel data dataframe
    """
    processor = DataProcessorRP()
    return processor.process_data(df)


class DataProcessorRFO:

    def to_snake_case(self, col):
        """Convert column names to snake_case format."""
        col = re.sub(r'[^\w\s/]', '', col)
        col = col.replace('/', ' ')
        col = col.replace('(', '').replace(')', '')
        col = col.replace(' ', '_')
        return col.lower()

    def detect_type(self, value):
        """Detect the appropriate data type for a value."""
        pattern_float = r'^-?\d+(?:\.\d+)?$'
        value_str = str(value).strip()
        if value_str.lower() in ['inf', '-inf']:
            return float
        if re.match(pattern_float, value_str):
            return float
        else:
            return str

    def set_columns_types(self, dataframe):
        """Set appropriate data types for all columns in the dataframe."""
        for column in dataframe.columns:
            values = dataframe[column].dropna()
            if values.empty:
                continue

            dtype = self.detect_type(values.iloc[0])
            try:
                dataframe[column] = dataframe[column].astype(dtype)
            except Exception as e:
                print(f"Error converting column {column}: {e}")

        return dataframe

    def parse_materials(self, value):
        """Parse material/grade values and extract steel grade and suffix."""
        if pd.isna(value):
            return pd.Series([np.nan, np.nan])

        parts = re.split(r'[ +\-]', value)
        steel_grade = parts[0].upper()
        suffix = np.nan
        if len(parts) > 1:
            suffix = parts[1].upper()

        return pd.Series([steel_grade, suffix])

    def normalize_steel_grade(self, df):
        """Normalize steel grade data by parsing grade and suffix information."""
        df[["steel_grade", "grade_suffix"]
           ] = df["grade"].apply(self.parse_materials)
        df = df.drop(["grade"], axis=1)
        return df

    def clean_nans(self, dataframe):
        """Convert string representations of NaN to actual NaN values in object columns."""
        for column in dataframe.columns:
            if dataframe[column].dtype == 'object':
                # Replace various string representations of NaN with actual NaN
                dataframe[column] = dataframe[column].replace({
                    'nan': np.nan,
                    'NaN': np.nan,
                    'NAN': np.nan,
                    'null': np.nan,
                    'NULL': np.nan,
                    'None': np.nan,
                    'NONE': np.nan,
                    '': np.nan,
                    ' ': np.nan,
                    'n/a': np.nan,
                    'N/A': np.nan,
                    'na': np.nan,
                    'NA': np.nan,
                    "none": np.nan
                })

        return dataframe

    def process_data(self, df):

        # Apply all transformations
        df = self.normalize_steel_grade(df)
        df = self.clean_nans(df)

        # Set column types and convert to snake_case
        # df = self.set_columns_types(df)
        df.columns = [self.to_snake_case(col) for col in df.columns]

        # Clean up
        df = df.dropna(axis=1, how='all')
        df = df.dropna(axis=0, how='all')
        df = df.loc[~df["id"].isna()]

        return df
