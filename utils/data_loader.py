import streamlit as st
import numpy as np
import pandas as pd

# --- MONKEY PATCH FOR NUMPY 2.0 BUG ---
# This patch is placed here because this is the file that directly interacts 
# with AIF360 and Pandas dataframes. It prevents the strict typing crash.
_original_issubdtype = np.issubdtype
def _safe_issubdtype(arg1, arg2):
    try:
        return _original_issubdtype(arg1, arg2)
    except TypeError:
        return False
np.issubdtype = _safe_issubdtype
# --------------------------------------

from aif360.datasets import GermanDataset
from aif360.datasets.german_dataset import default_preprocessing

@st.cache_data(show_spinner=False)
def load_and_prep_data(attribute_choice):
    """
    Loads the German Credit Dataset and applies necessary pre-processing 
    based on the selected protected attribute (Sex or Age).
    """
    
    def safe_preprocessing(df):
        """
        A custom preprocessing function to prevent Pandas 2.0+ from crashing 
        when AIF360 attempts to mix floats and strings.
        """
        df = default_preprocessing(df)
        
        if attribute_choice == "Sex (Male vs Female)":
            # Bypass strict typing when AIF360 injects 1.0 into the text column
            df['sex'] = df['sex'].astype(object) 
        else:
            # When Age is protected, AIF360 leaves 'sex' as text. We must make it numeric!
            df['sex'] = df['sex'].replace({'male': 1.0, 'female': 0.0}).astype(float)
            
        return df

    if attribute_choice == "Sex (Male vs Female)":
        prot_attr = 'sex'
        priv_classes = [['male']]
        priv_groups = [{'sex': 1.0}]
        unpriv_groups = [{'sex': 0.0}]
    else:
        prot_attr = 'age'
        priv_classes = [lambda x: x >= 26] 
        priv_groups = [{'age': 1.0}]
        unpriv_groups = [{'age': 0.0}]

    dataset = GermanDataset(
        protected_attribute_names=[prot_attr],
        privileged_classes=priv_classes,
        features_to_drop=['personal_status'],
        custom_preprocessing=safe_preprocessing
    )
    # Split the dataset into 70% training and 30% testing
    dataset_train, dataset_test = dataset.split([0.7], shuffle=True, seed=42)
    return dataset_train, dataset_test, priv_groups, unpriv_groups