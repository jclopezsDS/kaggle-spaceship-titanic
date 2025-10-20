import jinja2
import warnings
import logging
from itertools import combinations

import catboost as cb
import lightgbm as lgb
import matplotlib.pyplot as plt
import missingno as msno
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from prettytable import PrettyTable
from scipy import stats
from tqdm.notebook import tqdm_notebook
import xgboost as xgb
from sklearn.feature_selection import mutual_info_classif
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.experimental import enable_iterative_imputer
from sklearn.ensemble import (
   ExtraTreesRegressor,
   RandomForestClassifier,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
   accuracy_score,
   precision_recall_curve,
   roc_curve
)
from sklearn.model_selection import (
   KFold,
   StratifiedKFold,
   cross_val_score
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import (
   FunctionTransformer,
   MinMaxScaler,
   PowerTransformer,
   RobustScaler,
   StandardScaler,
   QuantileTransformer
)
from category_encoders import TargetEncoder
from yellowbrick.cluster import KElbowVisualizer
import joblib
import optuna
import shap
import lime
import lime.lime_tabular as lime_tabular

import tools

warnings.filterwarnings("ignore")
pd.pandas.set_option("display.max_columns", None)
sns.set(style="darkgrid", font_scale=1.4)
tqdm_notebook.get_lock().locks = []
tools.configure_display_options()

def configure_display_options():
    pd.set_option('display.max_rows', None)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_colwidth', None)
    pd.set_option('display.width', None)
    pd.set_option('display.precision', 3)
    pd.set_option('display.max_info_columns', 100)
    pd.set_option('display.max_info_rows', 100)
    pd.set_option('display.max_seq_items', 100)
    warnings.filterwarnings('ignore')
    logging.getLogger("optuna").setLevel(logging.WARNING)

def feature_engineering_initial(df):
    print("=== INITIAL FEATURE ENGINEERING ===")
    
    df = df.copy()
    
    df['PassengerGroup'] = df['PassengerId'].str.split('_').str[0]
    print(f"Extracted PassengerGroup from PassengerId")

    def split_cabin(cabin):
        if pd.isna(cabin):
            return np.nan, np.nan, np.nan
        try:
            deck, num, side = cabin.split('/')
            return deck, int(num), side
        except (ValueError, AttributeError):
            return np.nan, np.nan, np.nan
    
    cabin_split = df['Cabin'].apply(split_cabin).apply(pd.Series)
    df['CabinDeck'] = cabin_split[0]
    df['CabinNum'] = cabin_split[1].astype('Int64')
    df['CabinSide'] = cabin_split[2]
    
    cabin_extracted = df['Cabin'].notna().sum()
    print(f"Extracted CabinDeck, CabinNum, CabinSide from {cabin_extracted} Cabin entries")
    
    df = df.drop(['PassengerId', 'Cabin', 'Name'], axis=1)
    print("Dropped PassengerId, Cabin, Name")
    
    print(f"\nNew shape: {df.shape}")
    print(f"New columns: {list(df.columns)}")
    
    return df

def feature_engineering_initial_v2(df):
    print("=== INITIAL FEATURE ENGINEERING V2 ===")
    df = df.copy()
    df['PassengerId'] = df['PassengerId'].astype(str)
    df['PassengerGroup'] = df['PassengerId'].str.split('_').str[0]
    print(f"Extracted PassengerGroup from PassengerId")
    def _extract_last(name):
        if pd.isna(name):
            return 'unknown'
        s = str(name).strip()
        if s == '':
            return 'unknown'
        if ',' in s:
            last = s.split(',')[0].strip()
        else:
            tokens = s.split()
            last = tokens[-1] if len(tokens) > 1 else tokens[0]
        last = last.strip().replace('.', '').replace('"', '').replace("'", "").lower()
        return last or 'unknown'
    df['LastName'] = df['Name'].apply(_extract_last)
    df['SurnameMissing'] = (df['LastName'] == 'unknown').astype(int)
    surname_counts = df.loc[df['SurnameMissing'] == 0].groupby('LastName')['PassengerId'].transform('count')
    df['SurnameCount'] = surname_counts
    df['SameSurnameInGroup'] = np.where(
        (df['SurnameMissing'] == 0) &
        (df.groupby(['PassengerGroup', 'LastName'])['PassengerId'].transform('count') > 1),
        1, 0
    )
    def split_cabin(cabin):
        if pd.isna(cabin):
            return np.nan, np.nan, np.nan
        try:
            deck, num, side = cabin.split('/')
            return deck, int(num), side
        except (ValueError, AttributeError):
            return np.nan, np.nan, np.nan
    cabin_split = df['Cabin'].apply(split_cabin).apply(pd.Series)
    df['CabinDeck'] = cabin_split[0]
    df['CabinNum'] = cabin_split[1].astype('Int64')
    df['CabinSide'] = cabin_split[2]
    print(f"Extracted CabinDeck, CabinNum, CabinSide from {df['Cabin'].notna().sum()} Cabin entries")
    df = df.drop(['PassengerId', 'Cabin', 'Name', 'LastName'], axis=1)
    print("Dropped PassengerId, Cabin, Name, LastName")
    print(f"New shape: {df.shape}")
    print(f"New columns: {list(df.columns)}")
    return df

def explore_unique_values(df):
    print("Unique values by feature:")
    print("-" * 50)

    for column in df.columns:
        unique_values = df[column].unique()
        num_unique = len(unique_values)
        
        if num_unique < 10:
            print(f"{column}: {num_unique} unique values - {list(unique_values)}")
        else:
            print(f"{column}: {num_unique} unique values")
            print(f"First 3 examples: {df[column].head(3).tolist()}")
        
        print("-" * 50)
    
    return df

def analyze_cryosleep_spending_relationship(df):
    spending_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
    df_temp = df.copy()
    df_temp['total_spending'] = df_temp[spending_cols].sum(axis=1)
    
    crosstab = pd.crosstab(df_temp['CryoSleep'], df_temp['total_spending']==0, margins=True, dropna=False)
    print("Contingency table (CryoSleep vs Spending=0):")
    print(crosstab)
    
    cryo_true = df_temp[df_temp['CryoSleep'] == True]
    cryo_violations = (cryo_true[spending_cols].sum(axis=1) > 0).sum()
    print(f"\nCryoSleep=True with spending > 0: {cryo_violations}")
    
    has_spending_nan_cryo = df_temp[(df_temp[spending_cols].sum(axis=1) > 0) & (df_temp['CryoSleep'].isna())].shape[0]
    no_spending_nan_cryo = df_temp[(df_temp[spending_cols].sum(axis=1) == 0) & (df_temp['CryoSleep'].isna())].shape[0]
    
    print(f"Spending > 0 but CryoSleep=NaN: {has_spending_nan_cryo}")
    print(f"Spending = 0 but CryoSleep=NaN: {no_spending_nan_cryo}")
    
    return df

def analyze_cryosleep_vip_relationship(df):
   print("=== CROSS ANALYSIS: CryoSleep vs VIP ===")
   
   crosstab = pd.crosstab(df['CryoSleep'], df['VIP'], margins=True, dropna=False)
   print("\nContingency table (CryoSleep vs VIP):")
   print(crosstab)
   
   cryo_true = df[df['CryoSleep'] == True]
   cryo_with_vip = (cryo_true['VIP'] == True).sum()
   print(f"\nCryoSleep=True with VIP=True: {cryo_with_vip}")
   
   vip_true = df[df['VIP'] == True]
   vip_with_cryo = (vip_true['CryoSleep'] == True).sum()
   vip_missing_cryo = vip_true['CryoSleep'].isna().sum()
   
   print(f"VIP=True with CryoSleep=True: {vip_with_cryo}")
   print(f"VIP=True with CryoSleep=NaN: {vip_missing_cryo}")
   
   return df

def analyze_cryosleep_impute_spending(df):
   spending_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
   
   print("=== DETERMINISTIC IMPUTATION: CryoSleep=True → All Spending = 0 ===")
   
   cryo_true = df[df['CryoSleep'] == True]
   
   print(f"\nTotal passengers with CryoSleep=True: {len(cryo_true)}")
   
   print("\n=== MISSING SPENDING VALUES FOR CryoSleep=True ===")
   for col in spending_cols:
       missing_spending = cryo_true[col].isna().sum()
       print(f"CryoSleep=True with {col}=NaN (can impute to 0): {missing_spending}")
   
   total_imputations = 0
   for col in spending_cols:
       total_imputations += cryo_true[col].isna().sum()
   
   print(f"\nTotal spending values that can be deterministically imputed to 0: {total_imputations}")
   
   print("\n=== VERIFICATION (should all be 0) ===")
   for col in spending_cols:
       non_zero_cryo = ((cryo_true[col] > 0).sum())
       print(f"CryoSleep=True with {col} > 0: {non_zero_cryo}")
   
   return df

def impute_deterministic_values(df):
    spending_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
    df_temp = df.copy()
    df_temp['total_spending'] = df_temp[spending_cols].sum(axis=1)
    
    print("=== DETERMINISTIC IMPUTATION - 2 RULES ===")
    
    initial_cryo_missing = df['CryoSleep'].isna().sum()
    initial_spending_missing = sum(df[col].isna().sum() for col in spending_cols)
    
    print(f"Initial missing - CryoSleep: {initial_cryo_missing}, Spending: {initial_spending_missing}")
    
    rule1_cases = (df_temp['total_spending'] > 0) & df['CryoSleep'].isna()
    rule1_count = rule1_cases.sum()
    df.loc[rule1_cases, 'CryoSleep'] = False
    
    rule2_count = 0
    cryo_true_mask = df['CryoSleep'] == True
    for col in spending_cols:
        missing_spending = cryo_true_mask & df[col].isna()
        count = missing_spending.sum()
        df.loc[missing_spending, col] = 0
        rule2_count += count
    
    total_imputed = rule1_count + rule2_count
    print(f"Rule 1 (spending > 0 → CryoSleep=False): {rule1_count} cases")
    print(f"Rule 2 (CryoSleep=True → spending NaN=0): {rule2_count} cases")
    print(f"Total deterministic imputations: {total_imputed}")
    
    final_cryo_missing = df['CryoSleep'].isna().sum()
    final_spending_missing = sum(df[col].isna().sum() for col in spending_cols)
    
    print(f"Final missing - CryoSleep: {final_cryo_missing}, Spending: {final_spending_missing}")
    
    return df

def prepare_imputation_data(df):
    print("=== PREPARING DATA FOR MICE IMPUTATION ===")
    
    available_cols = df.columns.tolist()
    print(f"Available columns: {available_cols}")
    
    numerical_features = [
        'Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 
        'Spa', 'VRDeck', 'CabinNum'
    ]
    
    binary_features = ['CryoSleep', 'VIP', 'Transported', 'CabinSide']
    
    nominal_features = ['HomePlanet', 'Destination']
    
    ordinal_features = ['CabinDeck', 'PassengerGroup']
    
    categorical_features = binary_features + nominal_features + ordinal_features
    
    numerical_features = [col for col in numerical_features if col in available_cols]
    binary_features = [col for col in binary_features if col in available_cols]
    nominal_features = [col for col in nominal_features if col in available_cols]
    ordinal_features = [col for col in ordinal_features if col in available_cols]
    categorical_features = [col for col in categorical_features if col in available_cols]
    
    imputation_features = numerical_features + categorical_features
    
    print(f"Numerical features ({len(numerical_features)}): {numerical_features}")
    print(f"Binary features ({len(binary_features)}): {binary_features}")
    print(f"Nominal features ({len(nominal_features)}): {nominal_features}")
    print(f"Ordinal features ({len(ordinal_features)}): {ordinal_features}")
    
    expected_features = [
        'Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck',
        'CabinNum', 'HomePlanet', 'CryoSleep', 'Destination',
        'VIP', 'CabinDeck', 'CabinSide', 'PassengerGroup'
    ]
    missing_features = [col for col in expected_features if col not in available_cols]
    if missing_features:
        print(f"WARNING: Missing expected features: {missing_features}")
    
    try:
        df_impute = df[imputation_features].copy()
    except KeyError as e:
        print(f"ERROR: Cannot access columns: {e}")
        available_imputation_features = [col for col in imputation_features if col in available_cols]
        df_impute = df[available_imputation_features].copy()
        print(f"Using available features only: {available_imputation_features}")
    
    missing_before = df_impute.isnull().sum()
    print(f"\nMissing values before processing:")
    for col, missing in missing_before[missing_before > 0].items():
        missing_percentage = (missing / len(df_impute)) * 100
        print(f"  {col}: {missing:,} ({missing_percentage:.2f}%)")
    
    print(f"\nData preparation summary:")
    print(f"  Total samples: {len(df_impute):,}")
    print(f"  Total features: {len(df_impute.columns)}")
    print(f"  Features with missing values: {(missing_before > 0).sum()}")
    
    return df_impute, numerical_features, binary_features, nominal_features, ordinal_features

def prepare_imputation_data_v2(df):
    print("=== PREPARING DATA FOR MICE IMPUTATION V2 ===")
    available_cols = df.columns.tolist()
    print(f"Available columns: {available_cols}")
    numerical_features = [
        'Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 
        'Spa', 'VRDeck', 'CabinNum', 'total_spending', 'SurnameCount'
    ]
    binary_features = ['CryoSleep', 'VIP', 'Transported', 'SurnameMissing', 'SameSurnameInGroup']
    nominal_features = ['HomePlanet', 'Destination', 'CabinSide']
    ordinal_features = ['CabinDeck', 'PassengerGroup']
    categorical_features = binary_features + nominal_features + ordinal_features
    numerical_features = [col for col in numerical_features if col in available_cols]
    binary_features = [col for col in binary_features if col in available_cols]
    nominal_features = [col for col in nominal_features if col in available_cols]
    ordinal_features = [col for col in ordinal_features if col in available_cols]
    categorical_features = [col for col in categorical_features if col in available_cols]
    imputation_features = numerical_features + categorical_features
    print(f"Numerical features ({len(numerical_features)}): {numerical_features}")
    print(f"Binary features ({len(binary_features)}): {binary_features}")
    print(f"Nominal features ({len(nominal_features)}): {nominal_features}")
    print(f"Ordinal features ({len(ordinal_features)}): {ordinal_features}")
    expected_features = [
        'Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck',
        'CabinNum', 'total_spending', 'HomePlanet', 'CryoSleep', 'Destination',
        'VIP', 'CabinDeck', 'CabinSide', 'PassengerGroup', 'SurnameCount',
        'SurnameMissing', 'SameSurnameInGroup'
    ]
    missing_features = [col for col in expected_features if col not in available_cols]
    if missing_features:
        print(f"WARNING: Missing expected features: {missing_features}")
    try:
        df_impute = df[imputation_features].copy()
    except KeyError as e:
        print(f"ERROR: Cannot access columns: {e}")
        available_imputation_features = [col for col in imputation_features if col in available_cols]
        df_impute = df[available_imputation_features].copy()
        print(f"Using available features only: {available_imputation_features}")
    missing_before = df_impute.isnull().sum()
    print(f"\nMissing values before processing:")
    for col, missing in missing_before[missing_before > 0].items():
        missing_percentage = (missing / len(df_impute)) * 100
        print(f"  {col}: {missing:,} ({missing_percentage:.2f}%)")
    print(f"\nData preparation summary:")
    print(f"  Total samples: {len(df_impute):,}")
    print(f"  Total features: {len(df_impute.columns)}")
    print(f"  Features with missing values: {(missing_before > 0).sum()}")
    return df_impute, numerical_features, binary_features, nominal_features, ordinal_features

def encode_categorical_features(df_impute, binary_features, nominal_features, ordinal_features):
    from sklearn.preprocessing import OrdinalEncoder
    
    print("=== ENCODING CATEGORICAL FEATURES ===")
    
    df_encoded = df_impute.copy()
    encoders_dict = {
        'binary': {},
        'nominal': {},
        'ordinal': {}
    }
    
    binary_processed = 0
    for col in binary_features:
        if col not in df_encoded.columns:
            continue
        
        if col == 'CabinSide':
            df_encoded[col] = pd.to_numeric(df_encoded[col], errors='coerce')
        elif df_encoded[col].dtype == 'bool':
            df_encoded[col] = df_encoded[col].astype('Int64')
        else:
            df_encoded[col] = df_encoded[col].map({True: 1, False: 0, 'True': 1, 'False': 0})
        binary_processed += 1
    
    print(f"Binary features encoded: {binary_processed}/{len(binary_features)}")
    
    ordinal_processed = 0
    for col in ordinal_features:
        if col not in df_encoded.columns:
            continue
        
        if col == 'CabinDeck':
            unique_decks = sorted([x for x in df_encoded[col].unique() if pd.notna(x)])
            deck_mapping = {deck: idx for idx, deck in enumerate(unique_decks)}
            df_encoded[col] = df_encoded[col].map(deck_mapping)
            encoders_dict['ordinal'][col] = {'mapping': deck_mapping, 'reverse': {v: k for k, v in deck_mapping.items()}}
        else:
            oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1, dtype=int)
            mask = df_encoded[col].notna()
            if mask.any():
                df_encoded.loc[mask, col] = oe.fit_transform(df_encoded.loc[mask, col].astype(str).values.reshape(-1, 1)).flatten()
            df_encoded[col] = pd.to_numeric(df_encoded[col], errors='coerce')
            encoders_dict['ordinal'][col] = oe
        ordinal_processed += 1
    
    print(f"Ordinal features encoded: {ordinal_processed}/{len(ordinal_features)}")
    
    existing_nominal = [col for col in nominal_features if col in df_encoded.columns]
    
    if existing_nominal:
        print(f"\nProcessing {len(existing_nominal)} nominal features:")
        for col in existing_nominal:
            missing_count = df_encoded[col].isnull().sum()
            unique_count = df_encoded[col].nunique()
            
            dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=False, dtype=int)
            
            missing_mask = df_encoded[col].isnull()
            if missing_count > 0:
                dummies.loc[missing_mask, :] = np.nan
            
            print(f"  {col}: {unique_count} categories, {missing_count} missing → {len(dummies.columns)} dummies")
            
            df_encoded = pd.concat([df_encoded, dummies], axis=1)
            df_encoded.drop(col, axis=1, inplace=True)
            
            encoders_dict['nominal'][col] = {
                'categories': dummies.columns.tolist(),
                'prefix': col
            }
    
    print(f"\n=== ENCODING SUMMARY ===")
    print(f"Shape: {df_impute.shape} → {df_encoded.shape} (+{df_encoded.shape[1] - df_impute.shape[1]} features)")
    
    missing_after = df_encoded.isnull().sum()
    features_with_missing = (missing_after > 0).sum()
    total_missing = missing_after.sum()
    
    print(f"Missing values: {total_missing:,} across {features_with_missing} features")
    
    if features_with_missing > 0:
        missing_details = missing_after[missing_after > 0]
        for feature, count in missing_details.items():
            print(f"  {feature}: {count}")
    
    dummy_cols = [col for col in df_encoded.columns if any(col.startswith(f'{nom_col}_') for nom_col in existing_nominal)]
    if dummy_cols:
        total_dummy_missing = df_encoded[dummy_cols].isnull().sum().sum()
        print(f"Dummy columns missing values: {total_dummy_missing} (NaN preserved: {'✓' if total_dummy_missing > 0 else '✗'})")
    
    non_numeric = df_encoded.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        print(f"WARNING: Non-numeric columns: {non_numeric}")
    else:
        print("✓ All features numeric - ready for MICE")
    
    return df_encoded, encoders_dict

def transform_categorical_features(df_impute, encoders_dict, binary_features, nominal_features, ordinal_features):
    print("=== TRANSFORMING CATEGORICAL FEATURES (TEST) ===")
    
    df_encoded = df_impute.copy()
    
    binary_processed = 0
    for col in binary_features:
        if col not in df_encoded.columns:
            continue
        
        if col == 'CabinSide':
            df_encoded[col] = pd.to_numeric(df_encoded[col], errors='coerce')
        elif col in ['CryoSleep', 'VIP']:
            df_encoded[col] = pd.to_numeric(df_encoded[col], errors='coerce')
        elif df_encoded[col].dtype == 'bool':
            df_encoded[col] = df_encoded[col].astype('Int64')
        else:
            df_encoded[col] = df_encoded[col].map({True: 1, False: 0, 'True': 1, 'False': 0})
        binary_processed += 1
    
    print(f"Binary features encoded: {binary_processed}/{len(binary_features)}")
    
    ordinal_processed = 0
    for col in ordinal_features:
        if col not in df_encoded.columns or col not in encoders_dict['ordinal']:
            continue
        
        if col == 'CabinDeck':
            deck_mapping = encoders_dict['ordinal'][col]['mapping']
            df_encoded[col] = df_encoded[col].map(deck_mapping)
        else:
            oe = encoders_dict['ordinal'][col]
            mask = df_encoded[col].notna()
            if mask.any():
                try:
                    known_values = df_encoded.loc[mask, col].astype(str).values.reshape(-1, 1)
                    df_encoded.loc[mask, col] = oe.transform(known_values).flatten()
                    df_encoded[col] = pd.to_numeric(df_encoded[col], errors='coerce')
                except Exception as e:
                    print(f"Error transforming {col}: {e}")
                    df_encoded[col] = pd.to_numeric(df_encoded[col], errors='coerce')
        ordinal_processed += 1
    
    print(f"Ordinal features encoded: {ordinal_processed}/{len(ordinal_features)}")
    
    existing_nominal = [col for col in nominal_features if col in df_encoded.columns]
    
    if existing_nominal:
        print(f"\nProcessing {len(existing_nominal)} nominal features:")
        for col in existing_nominal:
            if col not in encoders_dict['nominal']:
                continue
                
            missing_count = df_encoded[col].isnull().sum()
            
            encoder_info = encoders_dict['nominal'][col]
            expected_dummies = encoder_info['categories']
            
            dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=False, dtype=int)
            
            for expected_col in expected_dummies:
                if expected_col not in dummies.columns:
                    dummies[expected_col] = 0
            
            dummies = dummies[expected_dummies]
            
            missing_mask = df_encoded[col].isnull()
            if missing_count > 0:
                dummies.loc[missing_mask, :] = np.nan
            
            print(f"  {col}: {missing_count} missing → {len(dummies.columns)} dummies")
            
            df_encoded = pd.concat([df_encoded, dummies], axis=1)
            df_encoded.drop(col, axis=1, inplace=True)
    
    print(f"\n=== TRANSFORM SUMMARY ===")
    print(f"Shape: {df_impute.shape} → {df_encoded.shape}")
    
    missing_after = df_encoded.isnull().sum()
    features_with_missing = (missing_after > 0).sum()
    total_missing = missing_after.sum()
    
    if features_with_missing > 0:
        missing_details = missing_after[missing_after > 0]
        for feature, count in missing_details.items():
            print(f"  {feature}: {count}")
    
    dummy_cols = [col for col in df_encoded.columns if any(col.startswith(f'{nom_col}_') for nom_col in existing_nominal)]
    if dummy_cols:
        total_dummy_missing = df_encoded[dummy_cols].isnull().sum().sum()
        print(f"Dummy columns missing values: {total_dummy_missing} (NaN preserved: {'✓' if total_dummy_missing > 0 else '✗'})")
    
    non_numeric = df_encoded.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        print(f"WARNING: Non-numeric columns: {non_numeric}")
    else:
        print("✓ All features numeric - ready for MICE")
    
    return df_encoded

def iterative_imputation(df_encoded):
    print("=== ITERATIVE IMPUTATION ===")
    print(f"Input shape: {df_encoded.shape}")
    
    target_col = None
    if 'Transported' in df_encoded.columns:
        target_col = df_encoded['Transported'].copy()
        df_encoded = df_encoded.drop(columns=['Transported'])
        print("Target column 'Transported' excluded from imputation")
    
    missing_counts = df_encoded.isnull().sum()
    features_with_missing = missing_counts[missing_counts > 0]
    total_missing = missing_counts.sum()
    
    print(f"Total missing values: {total_missing}")
    print(f"Features with missing values: {len(features_with_missing)}")
    
    if len(features_with_missing) > 0:
        print(f"Missing values by feature:")
        for feature, count in features_with_missing.items():
            percentage = (count / len(df_encoded)) * 100
            print(f"  {feature}: {count} ({percentage:.1f}%)")
    
    all_null_cols = df_encoded.columns[df_encoded.isnull().all()].tolist()
    all_same_cols = df_encoded.columns[df_encoded.nunique() <= 1].tolist()
    
    if all_null_cols:
        print(f"WARNING: Columns with all NaN: {all_null_cols}")
        print("These will be dropped before imputation")
        df_encoded = df_encoded.drop(columns=all_null_cols)
    
    if all_same_cols:
        print(f"INFO: Constant columns detected: {all_same_cols}")
    
    numeric_df = df_encoded.select_dtypes(include=[np.number])
    if len(numeric_df.columns) > 0:
        try:
            has_non_finite = ~np.isfinite(numeric_df.values).all()
            if has_non_finite:
                print("WARNING: Non-finite values (inf, -inf) detected - will be replaced with NaN")
                df_encoded = df_encoded.replace([np.inf, -np.inf], np.nan)
        except TypeError:
            print("INFO: Skipping non-finite check due to mixed data types")
    
    imputer = IterativeImputer(
        estimator=RandomForestRegressor(
            n_estimators=50, 
            random_state=42, 
            n_jobs=-1,
            max_depth=10
        ),
        max_iter=5,
        random_state=42,
        n_nearest_features=None,
        verbose=1,
        skip_complete=True
    )
    
    print(f"\nFitting MICE imputer with RandomForest estimator...")
    print(f"Configuration: max_iter=5, n_estimators=50, max_depth=10")
    
    try:
        imputed_data = imputer.fit_transform(df_encoded)
        df_imputed = pd.DataFrame(imputed_data, columns=df_encoded.columns, index=df_encoded.index)
        
        if all_null_cols:
            for col in all_null_cols:
                df_imputed[col] = np.nan
            print(f"Re-added {len(all_null_cols)} all-null columns")
        
    except Exception as e:
        print(f"ERROR during imputation: {str(e)}")
        return df_encoded
    
    remaining_missing = df_imputed.isnull().sum().sum()
    print(f"\nOutput shape: {df_imputed.shape}")
    print(f"Missing values after imputation: {remaining_missing}")
    
    if remaining_missing == 0:
        print("✓ All missing values successfully imputed")
    else:
        print(f"⚠ Warning: {remaining_missing} missing values remain")
        remaining_features = df_imputed.columns[df_imputed.isnull().any()].tolist()
        print(f"Features with remaining NaN: {remaining_features}")
    
    print(f"\nApplying post-imputation corrections...")
    
    dummy_columns = [col for col in df_imputed.columns if '_' in col and 
                    any(col.startswith(f'{base}_') for base in df_imputed.columns if base != col)]
    
    binary_columns = [col for col in df_imputed.columns if 
                     col in dummy_columns or 
                     (df_imputed[col].dropna().nunique() == 2 and 
                      set(df_imputed[col].dropna().unique()).issubset({0, 1, 0.0, 1.0}))]
    
    if binary_columns:
        df_imputed[binary_columns] = df_imputed[binary_columns].round().clip(0, 1)
        print(f"Rounded {len(binary_columns)} binary/dummy features to [0,1]")
    
    ordinal_columns = ['CabinDeck', 'PassengerGroup']
    for col in ordinal_columns:
        if col in df_imputed.columns:
            if col == 'CabinDeck':
                df_imputed[col] = df_imputed[col].round().clip(0, 8).astype(int)
            else:
                df_imputed[col] = df_imputed[col].round().astype(int)
            print(f"Corrected {col} to integers with proper range")
    
    integer_columns = ['CabinNum']
    for col in integer_columns:
        if col in df_imputed.columns:
            df_imputed[col] = df_imputed[col].round().astype(int)
            print(f"Rounded {col} to integers")
    
    spending_columns = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
    for col in spending_columns:
        if col in df_imputed.columns:
            df_imputed[col] = df_imputed[col].clip(lower=0)
            print(f"Clipped {col} to non-negative values")
    
    dummy_groups = {}
    for col in dummy_columns:
        base = col.split('_')[0]
        if base not in dummy_groups:
            dummy_groups[base] = []
        dummy_groups[base].append(col)
    
    for base, cols in dummy_groups.items():
        if len(cols) > 1 and all(col in df_imputed.columns for col in cols):
            group_sum = df_imputed[cols].sum(axis=1)
            for col in cols:
                df_imputed[col] = df_imputed[col] / group_sum
            df_imputed[cols] = df_imputed[cols].fillna(1/len(cols))
            print(f"Normalized dummy group {base} to sum to 1")
    
    numeric_df_final = df_imputed.select_dtypes(include=[np.number])
    if len(numeric_df_final.columns) > 0:
        try:
            has_non_finite_final = ~np.isfinite(numeric_df_final.values).all()
            if has_non_finite_final:
                print("WARNING: Non-finite values remain after imputation")
                df_imputed = df_imputed.replace([np.inf, -np.inf], np.nan)
        except TypeError:
            print("INFO: Skipping final non-finite check due to mixed data types")
    
    if target_col is not None:
        df_imputed['Transported'] = target_col
        print("Target column 'Transported' restored after imputation")
    
    return df_imputed

def apply_deterministic_rules(df_imputed, df_encoded_original, encoders_dict):
    print("=== DETERMINISTIC RULES & FINAL VALIDATION ===")
    
    df_final = df_imputed.copy()
    spending_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
    
    initial_missing_cryo = df_final['CryoSleep'].isnull().sum()
    initial_missing_spending = df_final[spending_cols].isnull().sum().sum()
    
    print(f"Initial missing - CryoSleep: {initial_missing_cryo}, Spending: {initial_missing_spending}")
    
    rule1_cases = 0
    rule2_cases = 0
    spending_sum = df_final[spending_cols].sum(axis=1)
    
    mask_rule1 = (spending_sum > 0) & df_final['CryoSleep'].isnull()
    if mask_rule1.sum() > 0:
        df_final.loc[mask_rule1, 'CryoSleep'] = 0
        rule1_cases = mask_rule1.sum()
    
    mask_rule2 = (df_final['CryoSleep'] == 1) & (spending_sum > 0)
    if mask_rule2.sum() > 0:
        df_final.loc[df_final['CryoSleep'] == 1, spending_cols] = 0
        rule2_cases = mask_rule2.sum()
    
    total_deterministic = rule1_cases + rule2_cases
    
    print(f"Rule 1 (spending > 0 → CryoSleep=False): {rule1_cases} cases")
    print(f"Rule 2 (CryoSleep=True → spending=0): {rule2_cases} cases")
    print(f"Total deterministic imputations: {total_deterministic}")
    
    print(f"\n--- MICE DUMMY VALIDATION ---")
    _validate_mice_output(df_final, encoders_dict)
    
    print(f"\n--- STATISTICAL VALIDATION ---")
    _validate_imputation_quality(df_encoded_original, df_final)
    
    missing_final = df_final.isnull().sum().sum()
    violations = df_final[(df_final['CryoSleep'] == 1) & (df_final[spending_cols].sum(axis=1) > 0)].shape[0]
    
    print(f"\n--- FINAL VALIDATION ---")
    print(f"Total missing values: {missing_final}")
    print(f"Business rule violations: {violations}")
    print(f"Final shape: {df_final.shape}")
    
    if missing_final == 0 and violations == 0:
        print("✓ Data ready for modeling")
    else:
        print("✗ Issues detected - review required")
    
    return df_final

def _validate_mice_output(df_imputed, encoders_dict):
    issues_found = 0
    
    for col, info in encoders_dict['nominal'].items():
        dummy_cols = info['categories']
        if len(dummy_cols) > 1:
            row_sums = df_imputed[dummy_cols].sum(axis=1)
            
            min_sum, max_sum = row_sums.min(), row_sums.max()
            mean_sum = row_sums.mean()
            
            rows_not_one = (abs(row_sums - 1.0) > 0.01).sum()
            rows_negative = (row_sums < -0.01).sum()
            rows_above_one = (row_sums > 1.01).sum()
            
            status = "✓" if rows_not_one == 0 else "⚠"
            print(f"  {col}: sums [{min_sum:.3f}, {max_sum:.3f}], mean={mean_sum:.3f}")
            
            if rows_not_one > 0:
                print(f"    Issues: {rows_not_one} rows ≠ 1.0, {rows_negative} negative, {rows_above_one} > 1.0 {status}")
                issues_found += 1
            else:
                print(f"    Perfect dummy encoding {status}")
            
            outlier_rows = row_sums[(row_sums < 0.5) | (row_sums > 1.5)]
            if len(outlier_rows) > 0:
                print(f"    Extreme outliers: {len(outlier_rows)} rows with sums outside [0.5, 1.5]")
    
    if issues_found == 0:
        print("✓ All dummy variables properly sum to ~1.0")
    else:
        print(f"⚠ {issues_found} categorical features have dummy sum issues")
        print("Consider normalizing dummy columns or adjusting MICE parameters")

def _validate_imputation_quality(df_original, df_imputed):
    numerical_cols = ['Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck', 'CabinNum', 'total_spending']
    binary_cols = ['CryoSleep', 'VIP']
    
    print("Numerical features - Mean comparison:")
    for col in numerical_cols:
        if col in df_original.columns:
            orig_mean = df_original[col].mean()
            imp_mean = df_imputed[col].mean()
            diff_pct = abs(orig_mean - imp_mean) / orig_mean * 100 if orig_mean != 0 else 0
            status = "✓" if diff_pct < 5 else "⚠"
            print(f"  {col}: {orig_mean:.2f} → {imp_mean:.2f} ({diff_pct:.1f}%) {status}")
    
    print("\nBinary features - Distribution comparison:")
    for col in binary_cols:
        if col in df_original.columns:
            orig_prop = df_original[col].mean()
            imp_prop = df_imputed[col].mean()
            diff_pct = abs(orig_prop - imp_prop) / orig_prop * 100 if orig_prop != 0 else 0
            status = "✓" if diff_pct < 5 else "⚠"
            print(f"  {col}: {orig_prop:.3f} → {imp_prop:.3f} ({diff_pct:.1f}%) {status}")
    
    key_correlations = [('Age', 'total_spending'), ('CryoSleep', 'RoomService')]
    print("\nKey correlations preserved:")
    for col1, col2 in key_correlations:
        if col1 in df_original.columns and col2 in df_original.columns:
            orig_corr = df_original[[col1, col2]].corr().iloc[0, 1]
            imp_corr = df_imputed[[col1, col2]].corr().iloc[0, 1]
            diff = abs(orig_corr - imp_corr)
            status = "✓" if diff < 0.05 else "⚠"
            print(f"  {col1}-{col2}: {orig_corr:.3f} → {imp_corr:.3f} (Δ{diff:.3f}) {status}")

def normalize_dummy_variables(df_final, encoders_dict):
    print("\n=== NORMALIZING DUMMY VARIABLES ===")
    
    normalized_count = 0
    
    for col, info in encoders_dict['nominal'].items():
        dummy_cols = info['categories']
        if len(dummy_cols) > 1:
            row_sums = df_final[dummy_cols].sum(axis=1)
            
            problematic_rows = abs(row_sums - 1.0) > 0.01
            if problematic_rows.sum() > 0:
                df_final.loc[:, dummy_cols] = df_final[dummy_cols].div(row_sums, axis=0).fillna(0)
                normalized_count += 1
                print(f"  Normalized {col}: {problematic_rows.sum()} problematic rows")
    
    if normalized_count > 0:
        print(f"✓ Normalized {normalized_count} categorical variables")
    else:
        print("✓ No normalization needed - all dummies sum correctly")
    
    return df_final

def perform_stratified_split(df, target_col='Transported', test_size=0.2, random_state=42):
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    print("\nSTEP 1: TRAIN-TEST SPLIT")
    
    print(f"Dataset: {df.shape[0]} samples, {X.shape[1]} features")
    print(f"Target distribution:")
    target_counts = y.value_counts().sort_index()
    for class_val, count in target_counts.items():
        print(f"  Class {class_val}: {count:,} ({(count / len(y)) * 100:.1f}%)")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state, 
        stratify=y
    )
    
    print(f"\nTrain set: {X_train.shape[0]:,} samples")
    train_dist = y_train.value_counts().sort_index()
    for class_val, count in train_dist.items():
        print(f"  Class {class_val}: {count:,} ({(count / len(y_train)) * 100:.1f}%)")
    
    print(f"\nTest set: {X_test.shape[0]:,} samples")
    test_dist = y_test.value_counts().sort_index()
    for class_val, count in test_dist.items():
        print(f"  Class {class_val}: {count:,} ({(count / len(y_test)) * 100:.1f}%)")
    
    return X_train, X_test, y_train, y_test

def apply_preprocessing(X_train, X_test, y_train=None, y_test=None):
   print("\nSTEP 2: PREPROCESSING PIPELINE")
   
   power_features = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck', 'total_spending', 'PassengerGroup']
   robust_features = ['Age', 'CabinNum']
   ordinal_features = ['CabinDeck']
   binary_features = [col for col in X_train.columns 
                     if col not in power_features + robust_features + ordinal_features]
   
   preprocessor = ColumnTransformer(
       transformers=[
           ('power', PowerTransformer(method='yeo-johnson'), power_features),
           ('robust', RobustScaler(), robust_features),
           ('ordinal', 'passthrough', ordinal_features),
       ],
       remainder='passthrough',
       verbose_feature_names_out=False
   )
   
   print("Preprocessing Strategy:")
   print(f"  Power Transform features: {', '.join(power_features)}")
   print(f"  Robust Scaled features: {', '.join(robust_features)}")
   print(f"  Ordinal features (preserved): {', '.join(ordinal_features)}")
   print(f"  Binary features (as-is): {len(binary_features)}")
   
   preprocessor.fit(X_train)
   
   X_train_processed = preprocessor.transform(X_train)
   X_test_processed = preprocessor.transform(X_test)
   
   feature_names = preprocessor.get_feature_names_out()
   X_train_processed = pd.DataFrame(X_train_processed, 
                                  columns=feature_names, 
                                  index=X_train.index)
   X_test_processed = pd.DataFrame(X_test_processed, 
                                 columns=feature_names, 
                                 index=X_test.index)
   
   print(f"\nSample Statistics (Training Set - Power Transformed):")
   for feature in power_features[:3]:
       print(f"  {feature}: Original μ={X_train[feature].mean():.1f}, Processed μ={X_train_processed[feature].mean():.2f}")
   
   return X_train_processed, X_test_processed, preprocessor

def advanced_feature_engineering(df_final, corr_threshold=0.05, mi_threshold=0.05):
    print("\nADVANCED FEATURE ENGINEERING")
    print("(Creating sophisticated variables based on EDA insights)")
    
    df_features = df_final.copy()
    
    print("\n1. Primary predictors - Binary features (solo nuevos, sin duplicar dummies existentes)")
    df_features['high_transport_dest'] = (
        (df_features['Destination_TRAPPIST-1e'] == 1) | 
        (df_features['Destination_PSO J318.5-22'] == 1)
    ).astype(int)
    
    print("\n2. Age-based features")
    df_features['age_young'] = (df_features['Age'] < 18).astype(int)
    df_features['age_prime'] = ((df_features['Age'] >= 18) & (df_features['Age'] <= 35)).astype(int)
    df_features['age_mature'] = (df_features['Age'] > 35).astype(int)
    df_features['age_squared'] = df_features['Age'] ** 2
    df_features['age_cubed'] = df_features['Age'] ** 3
    
    print("\n3. Cabin-based features")
    df_features['cabin_low'] = (df_features['CabinNum'] < 400).astype(int)
    df_features['cabin_high'] = (df_features['CabinNum'] > 800).astype(int)
    df_features['cabin_mid'] = ((df_features['CabinNum'] >= 400) & (df_features['CabinNum'] <= 800)).astype(int)
    
    print("\n4. Spending-based features")
    df_features['zero_spender'] = (
        (df_features['RoomService'] == 0) & 
        (df_features['FoodCourt'] == 0) & 
        (df_features['ShoppingMall'] == 0) & 
        (df_features['Spa'] == 0) & 
        (df_features['VRDeck'] == 0)
    ).astype(int)
    
    df_features['high_food_court'] = (df_features['FoodCourt'] > df_features['FoodCourt'].median()).astype(int)
    
    df_features['luxury_services'] = df_features['Spa'] + df_features['VRDeck']
    df_features['high_luxury'] = (df_features['luxury_services'] > df_features['luxury_services'].median()).astype(int)
    
    total_spending = (
        df_features['RoomService'] + df_features['FoodCourt'] + 
        df_features['ShoppingMall'] + df_features['Spa'] + df_features['VRDeck']
    )
    df_features['total_spending'] = total_spending
    df_features['high_spender'] = (total_spending > total_spending.quantile(0.75)).astype(int)
    df_features['low_spender'] = (total_spending < total_spending.quantile(0.25)).astype(int)
    
    df_features['food_preference'] = df_features['FoodCourt'] / (df_features['RoomService'] + 1)
    
    print("\n5. Interaction features (usando directamente dummies originales)")
    df_features['cryo_vip_interaction'] = df_features['CryoSleep'] * df_features['VIP']
    df_features['cryo_nonvip'] = df_features['CryoSleep'] * (1 - df_features['VIP'])
    df_features['awake_vip'] = (1 - df_features['CryoSleep']) * df_features['VIP']
    
    df_features['europa_to_trappist'] = df_features['HomePlanet_Europa'] * df_features['Destination_TRAPPIST-1e']
    df_features['earth_to_trappist'] = df_features['HomePlanet_Earth'] * df_features['Destination_TRAPPIST-1e']
    
    df_features['young_low_cabin'] = df_features['age_young'] * df_features['cabin_low']
    df_features['mature_high_cabin'] = df_features['age_mature'] * df_features['cabin_high']
    
    df_features['cryo_zero_spending'] = df_features['CryoSleep'] * df_features['zero_spender']
    df_features['awake_spender'] = (1 - df_features['CryoSleep']) * (1 - df_features['zero_spender'])
    
    df_features['vip_luxury_interaction'] = df_features['VIP'] * df_features['luxury_services']
    
    print("\n6. Advanced engineered features")
    deck_transport_rate = {0: 0.47, 1: 0.49, 2: 0.51, 3: 0.48, 4: 0.50, 5: 0.52, 6: 0.53, 7: 0.45}
    df_features['deck_transport_rate'] = df_features['CabinDeck'].map(deck_transport_rate).fillna(0.50)
    
    df_features['family_size'] = df_features.groupby('PassengerGroup')['PassengerGroup'].transform('count')
    df_features['solo_traveler'] = (df_features['family_size'] == 1).astype(int)
    df_features['large_family'] = (df_features['family_size'] > 4).astype(int)
    
    new_features = [
        'high_transport_dest', 'age_young', 'age_prime', 'age_mature',
        'age_squared', 'age_cubed', 'cabin_low', 'cabin_high', 'cabin_mid',
        'zero_spender', 'high_food_court', 'luxury_services', 'high_luxury',
        'total_spending', 'high_spender', 'low_spender', 'food_preference',
        'cryo_vip_interaction', 'cryo_nonvip', 'awake_vip',
        'europa_to_trappist', 'earth_to_trappist', 'young_low_cabin',
        'mature_high_cabin', 'cryo_zero_spending', 'awake_spender',
        'vip_luxury_interaction', 'deck_transport_rate',
        'family_size', 'solo_traveler', 'large_family'
    ]
    
    print("\n7. Feature evaluation and filtering")
    if 'Transported' in df_features.columns:
        feature_data = df_features[new_features].fillna(0)
        mi_scores = mutual_info_classif(feature_data, df_features['Transported'], random_state=42)
        
        golden_features = []
        strong_linear = []
        strong_nonlinear = []
        weak_features = []
        
        for i, feature in enumerate(new_features):
            corr = abs(df_features[feature].corr(df_features['Transported']))
            mi_score = mi_scores[i]
            
            if corr > corr_threshold and mi_score > mi_threshold:
                golden_features.append(feature)
            elif corr > corr_threshold:
                strong_linear.append(feature)
            elif mi_score > mi_threshold:
                strong_nonlinear.append(feature)
            else:
                weak_features.append(feature)
        
        selected_features = golden_features + strong_linear + strong_nonlinear
        df_features = df_features.drop(columns=weak_features)
        
        print(f"Golden features (both strong): {len(golden_features)}")
        print(f"Linear-only features: {len(strong_linear)}")
        print(f"Non-linear-only features: {len(strong_nonlinear)}")
        print(f"Removed weak features: {len(weak_features)}")
        print(f"Final selected features: {len(selected_features)}")
        
        feature_categories = {
            'golden': golden_features,
            'linear_only': strong_linear,
            'nonlinear_only': strong_nonlinear,
            'removed': weak_features,
            'selected': selected_features
        }
    else:
        selected_features = new_features
        feature_categories = {'selected': selected_features}
    
    print("\n8. Organizing variable types")
    continuous_vars = [
        'Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck', 
        'CabinNum', 'total_spending', 'PassengerGroup'
    ] + [
        f for f in selected_features if f in [
            'age_squared', 'age_cubed', 'luxury_services', 
            'food_preference', 'vip_luxury_interaction', 
            'deck_transport_rate', 'family_size'
        ]
    ]
    
    binary_vars = ['CryoSleep', 'VIP'] + \
                  [f for f in df_features.columns if f.startswith(('HomePlanet_', 'Destination_', 'CabinSide_'))] + \
                  [f for f in selected_features if f not in continuous_vars]
    
    print(f"Feature engineering complete: {len(selected_features)} features selected from {len(new_features)} created")
    
    return df_features, continuous_vars, binary_vars, feature_categories

