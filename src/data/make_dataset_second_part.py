import pandas as pd
import yaml

from src.paths import CONFIGS_DIR, PROJECT_ROOT

with open(CONFIGS_DIR / 'data_config.yaml') as f:
    config = yaml.safe_load(f)


def load_train():
    local_path = PROJECT_ROOT / config['paths']['raw_second_part']['train_data']
    df = pd.read_csv(local_path, low_memory=False).dropna(subset=['overall'])
    return _preprocess_columns(df)


def load_test():
    local_path = PROJECT_ROOT / config['paths']['raw_second_part']['test_data']
    df = pd.read_csv(local_path, low_memory=False)
    return _preprocess_columns(df)


def load_title_brand():
    local_path = PROJECT_ROOT / config['paths']['raw_second_part']['title_brand']
    return pd.read_csv(local_path, low_memory=False)


def load_train_with_brand():
    train = load_train()
    title_brand = load_title_brand()
    return train.merge(title_brand, on='asin', how='left')


def load_test_with_brand():
    test = load_test()
    title_brand = load_title_brand()
    return test.merge(title_brand, on='asin', how='left')


def _preprocess_columns(df):
    if pd.api.types.is_string_dtype(df['vote']):
        df['vote'] = df['vote'].str.replace(",", "", regex=False)
        df['vote'] = pd.to_numeric(df['vote'], errors='coerce').fillna(0)
    return df


if __name__ == '__main__':
    a = load_train_with_brand()
    print(a.info())
