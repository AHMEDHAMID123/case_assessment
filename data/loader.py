import pandas as pd


def load_csv(file_path: str) -> pd.DataFrame:
    return pd.read_csv(file_path)


def load_excel(file_path: str) -> pd.DataFrame:
    return pd.read_excel(file_path)


def load_data(file_path: str, file_type: str) -> pd.DataFrame:
    if file_type == 'csv':
        return load_csv(file_path)
    elif file_type == 'excel':
        return load_excel(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_type}")

# def load_config(config_path: str) -> Dict[str, Any]:
#     """Load configuration settings from a YAML file."""
#     import yaml
#     with open(config_path, 'r') as file:
#         return yaml.safe_load(file)
