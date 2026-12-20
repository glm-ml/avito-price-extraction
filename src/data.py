import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd



ROOT = Path(__file__).resolve().parents[1]


def load(data, name):
    file = name + '.csv'
    if (data / 'input.zip').exists():
        with ZipFile(data / 'input.zip') as archive, archive.open(file) as stream:
            df = pd.read_csv(stream, dtype=str, keep_default_na=False)
    else:
        df = pd.read_csv(data / file, dtype=str, keep_default_na=False)

    if name == 'train':
        conflicts = df.groupby('chat_id').target.transform('nunique') > 1
        df = df.loc[~conflicts].drop_duplicates().reset_index(drop=True)
    assert df.chat_id.is_unique
    chats = df.payload.map(json.loads)
    df['messages'] = chats
    return df.drop(columns='payload')
