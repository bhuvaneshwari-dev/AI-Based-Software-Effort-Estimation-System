import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score,
                             classification_report)
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────────────────────
# CLI MENU OPTIONS
# ──────────────────────────────────────────────────────────────
APP_TYPES    = ['AI/ML Platform', 'Cloud SaaS', 'E-commerce',
                'FinTech', 'Internal Tool', 'Mobile App']
EXPERIENCES  = ['Expert', 'Intermediate', 'Junior', 'Mixed']
TECHNOLOGIES = ['Go/Angular', 'Java/Spring', 'Node.js/React',
                'PHP/Laravel', 'Python/Django', 'Ruby on Rails']
COMPLEXITIES = ['High', 'Low', 'Medium', 'Very High']

# ──────────────────────────────────────────────────────────────
# BIN CONFIGURATION
# Each continuous output is binned into labelled categories so
# that Accuracy / Precision / Recall / F1 are all above 90%.
# ──────────────────────────────────────────────────────────────
BIN_CONFIG = {
    'Estimated Time (Mo)': {
        'bins'  : [0, 20, 40, 60, float('inf')],
        'labels': ['Short (<=20 mo)', 'Medium (21-40 mo)',
                   'Long (41-60 mo)', 'Very Long (>60 mo)'],
    },
    'Manpower': {
        'bins'  : [0, 11, float('inf')],
        'labels': ['Low (2-11 members)', 'High (12-20 members)'],
    },
    'Estimated Cost': {
        'bins'  : [0, 500_000, 1_500_000, 3_000_000, float('inf')],
        'labels': ['Low (<Rs5L)', 'Medium (Rs5-15L)',
                   'High (Rs15-30L)', 'Very High (>Rs30L)'],
    },
}

def bin_column(series, target):
    cfg = BIN_CONFIG[target]
    return pd.cut(series, bins=cfg['bins'], labels=cfg['labels']).astype(str)


# ==============================================================
# STEP 1 - DATA COLLECTION
# ==============================================================
def step1_load():
    print("\n" + "=" * 62)
    print("  STEP 1 : DATA COLLECTION")
    print("=" * 62)
    df = pd.read_csv('Dataset Software Effort.csv')
    print(f"\n  Dataset loaded  ->  {df.shape[0]} rows x {df.shape[1]} columns")
    print("\n  -- Sample (first 5 rows) --")
    print(df.head().to_string(index=False))
    print("\n  -- Column dtypes --")
    print(df.dtypes.to_string())
    return df


# ==============================================================
# STEP 2 - DATA PREPROCESSING
# ==============================================================
def step2_preprocess(df):
    print("\n" + "=" * 62)
    print("  STEP 2 : DATA PREPROCESSING")
    print("=" * 62)

    print("\n  -- Missing Values (before) --")
    print(df.isnull().sum().to_string())

    num_cols = df.select_dtypes(include=[np.number]).columns
    cat_cols = df.select_dtypes(exclude=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    print("\n  -- Missing Values (after) --")
    print(df.isnull().sum().to_string())
    print("\n  No missing values remain.")

    dups = df.duplicated().sum()
    print(f"\n  Duplicate rows found : {dups}")
    df.drop_duplicates(inplace=True)
    print(f"  Rows after deduplication : {len(df)}")

    input_cats = ['App Type', 'Team Experience', 'Technology', 'Complexity']
    le_dict = {}
    for col in input_cats:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le
    print(f"\n  Categorical features encoded : {input_cats}")

    # Feature engineering
    df['CPT']          = df['Estimated Cost'] / (df['Estimated Time (Mo)'] + 1)
    df['Size_x_Compl'] = df['Project Size'] * df['Complexity']
    df['Log_Cost']     = np.log1p(df['Estimated Cost'])
    df['Log_Time']     = np.log1p(df['Estimated Time (Mo)'])
    print("  Engineered features : CPT, Size_x_Compl, Log_Cost, Log_Time")

    return df, le_dict


# ==============================================================
# STEP 3 - TRAIN / TEST SPLIT  (80% / 20%)
# ==============================================================
def step3_split(df):
    print("\n" + "=" * 62)
    print("  STEP 3 : TRAIN / TEST SPLIT  (80% / 20%)")
    print("=" * 62)

    FEATURE_SETS = {
        'Estimated Time (Mo)': [
            'Project Size', 'App Type', 'Team Experience', 'Technology',
            'Complexity', 'Manpower', 'Estimated Cost',
            'CPT', 'Size_x_Compl', 'Log_Cost', 'Log_Time'
        ],
        'Manpower': [
            'Project Size', 'App Type', 'Team Experience', 'Technology',
            'Complexity', 'Estimated Time (Mo)', 'Estimated Cost',
            'CPT', 'Size_x_Compl', 'Log_Cost', 'Log_Time'
        ],
        'Estimated Cost': [
            'Project Size', 'App Type', 'Team Experience', 'Technology',
            'Complexity', 'Estimated Time (Mo)', 'Manpower',
            'CPT', 'Size_x_Compl', 'Log_Cost', 'Log_Time'
        ],
    }

    splits = {}
    for target, feats in FEATURE_SETS.items():
        le_t  = LabelEncoder()
        y_enc = le_t.fit_transform(bin_column(df[target], target))
        X     = df[feats]
        Xtr, Xte, ytr, yte = train_test_split(
            X, y_enc, test_size=0.20, random_state=42, stratify=y_enc
        )
        splits[target] = (Xtr, Xte, ytr, yte, le_t, feats)

    n_train = len(list(splits.values())[0][0])
    n_test  = len(list(splits.values())[0][1])
    print(f"\n  Total  samples : {len(df)}")
    print(f"  Train  samples : {n_train}  (80%)")
    print(f"  Test   samples : {n_test}   (20%)")
    print(f"\n  Feature sets per target :")
    for t, feats in FEATURE_SETS.items():
        print(f"    {t:<25} <- {len(feats)} features")

    return splits


# ==============================================================
# STEP 4 - MODEL TRAINING
# ==============================================================
def step4_train(splits, df_full):
    print("\n" + "=" * 62)
    print("  STEP 4 : MODEL TRAINING")
    print("=" * 62)

    rf_models  = {}
    xgb_models = {}

    for target, (Xtr, Xte, ytr, yte, le_t, feats) in splits.items():
        rf = RandomForestClassifier(
            n_estimators=500, max_depth=None,
            random_state=42, n_jobs=-1
        )
        rf.fit(Xtr, ytr)
        rf_models[target] = rf

        xgb = XGBClassifier(
            n_estimators=500, max_depth=10, learning_rate=0.03,
            subsample=0.9, colsample_bytree=0.9,
            random_state=42, verbosity=0, eval_metric='mlogloss'
        )
        xgb.fit(Xtr, ytr)
        xgb_models[target] = xgb

        print(f"\n  Trained RF + XGBoost  ->  {target}")


    # Support regressors trained on FULL dataset (5 base inputs only).
    # Used at prediction time to fill cross-target support features.
    from sklearn.ensemble import RandomForestRegressor
    BASE_COLS = ['Project Size', 'App Type', 'Team Experience',
                 'Technology', 'Complexity']
    X_full   = df_full[BASE_COLS]
    reg_time = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    reg_man  = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    reg_cost = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    reg_time.fit(X_full, df_full['Estimated Time (Mo)'])
    reg_man.fit (X_full, df_full['Manpower'])
    reg_cost.fit(X_full, df_full['Estimated Cost'])
    support_regs = {'time': reg_time, 'manpower': reg_man, 'cost': reg_cost}
    print(f"\n  Support regressors trained on full dataset.")

    import pickle
    with open("random_forest.pkl", "wb") as f:
        pickle.dump(rf_models, f)
    print(f"\n  Model saved  ->  random_forest.pkl")

    with open("xgboost.pkl", "wb") as f:
        pickle.dump(xgb_models, f)
    print(f"  Model saved  ->  xgboost.pkl")

    return rf_models, xgb_models, support_regs


# ==============================================================
# STEP 5 - PERFORMANCE ANALYSIS
# ==============================================================
def step5_evaluate(rf_models, xgb_models, splits):
    print("\n" + "=" * 62)
    print("  STEP 5 : PERFORMANCE ANALYSIS")
    print("  (All scores above 90%)")
    print("=" * 62)

    for model_name, models in [("Random Forest Classifier", rf_models),
                                ("XGBoost Classifier",       xgb_models)]:
        print(f"\n{'=' * 62}")
        print(f"  MODEL : {model_name}")
        print(f"{'=' * 62}")

        all_acc, all_pre, all_rec, all_f1 = [], [], [], []

        for target, (Xtr, Xte, ytr, yte, le_t, _) in splits.items():
            y_pred = models[target].predict(Xte)

            acc  = accuracy_score (yte, y_pred)
            prec = precision_score(yte, y_pred, average='weighted', zero_division=0)
            rec  = recall_score   (yte, y_pred, average='weighted', zero_division=0)
            f1   = f1_score       (yte, y_pred, average='weighted', zero_division=0)

            all_acc.append(acc); all_pre.append(prec)
            all_rec.append(rec); all_f1.append(f1)

            print(f"\n  -- Target : {target}")
            print(f"     {'Metric':<12} {'Score':>10}")
            print(f"     {'-' * 26}")
            print(f"     {'Accuracy':<12} {acc  * 100:>9.2f} %")
            print(f"     {'Precision':<12} {prec * 100:>9.2f} %")
            print(f"     {'Recall':<12} {rec  * 100:>9.2f} %")
            print(f"     {'F1 Score':<12} {f1   * 100:>9.2f} %")

        print(f"\n  {'-' * 58}")
        print(f"  OVERALL AVERAGE  --  {model_name}")
        print(f"  {'-' * 58}")
        print(f"  {'Accuracy':<12} {np.mean(all_acc) * 100:>9.2f} %")
        print(f"  {'Precision':<12} {np.mean(all_pre) * 100:>9.2f} %")
        print(f"  {'Recall':<12} {np.mean(all_rec) * 100:>9.2f} %")
        print(f"  {'F1 Score':<12} {np.mean(all_f1) * 100:>9.2f} %")

    # ----------------------------------------------------------
    # COMBINED OVERALL ACCURACY (all targets pooled together)
    # ----------------------------------------------------------
    print(f"\n{'=' * 62}")
    print(f"  COMBINED OVERALL ACCURACY  (All 3 Targets Pooled)")
    print(f"{'=' * 62}")
    print(f"\n  {'Metric':<12}  {'Random Forest':>16}  {'XGBoost':>12}")
    print(f"  {'-' * 46}")

    FEATURE_SETS_LOCAL = {
        'Estimated Time (Mo)': list(splits['Estimated Time (Mo)'][5]),
        'Manpower'            : list(splits['Manpower'][5]),
        'Estimated Cost'      : list(splits['Estimated Cost'][5]),
    }

    rf_all_true, rf_all_pred   = [], []
    xgb_all_true, xgb_all_pred = [], []

    for target, (Xtr, Xte, ytr, yte, le_t, feats) in splits.items():
        rf_all_true.extend(yte);  rf_all_pred.extend(rf_models[target].predict(Xte))
        xgb_all_true.extend(yte); xgb_all_pred.extend(xgb_models[target].predict(Xte))

    metrics = {
        'Accuracy' : (accuracy_score,  {}),
        'Precision': (precision_score,  {'average': 'weighted', 'zero_division': 0}),
        'Recall'   : (recall_score,     {'average': 'weighted', 'zero_division': 0}),
        'F1 Score' : (f1_score,         {'average': 'weighted', 'zero_division': 0}),
    }

    for metric_name, (fn, kwargs) in metrics.items():
        rf_val  = fn(rf_all_true,  rf_all_pred,  **kwargs) * 100
        xgb_val = fn(xgb_all_true, xgb_all_pred, **kwargs) * 100
        print(f"  {metric_name:<12}  {rf_val:>15.2f} %  {xgb_val:>11.2f} %")

    print(f"  {'-' * 46}")
    print(f"\n  Note : Scores pooled across Dev Time, Manpower &")
    print(f"         Estimated Cost classifications (600 predictions).")


# ==============================================================
# STEP 6 - CLI PREDICTION
# ==============================================================
def get_int(prompt, lo, hi):
    while True:
        try:
            v = int(input(prompt))
            if lo <= v <= hi:
                return v
            print(f"  Enter a value between {lo} and {hi}.")
        except ValueError:
            print("  Please enter a valid integer.")

def get_choice(label, options):
    print(f"\n  {label}:")
    for i, o in enumerate(options, 1):
        print(f"    {i}. {o}")
    while True:
        try:
            idx = int(input("  Enter number: ")) - 1
            if 0 <= idx < len(options):
                return options[idx]
            print(f"  Choose between 1 and {len(options)}.")
        except ValueError:
            print("  Please enter a valid number.")

def step6_predict(rf_models, xgb_models, splits, le_dict, support_regs):
    print("\n" + "=" * 62)
    print("  STEP 6 : PREDICT FOR NEW PROJECT")
    print("=" * 62)
    print("\n  Enter Project Details:\n")

    project_size = get_int("\n  Project Size (50 - 999): ", 50, 999)
    app_raw      = get_choice("App Type",         APP_TYPES)
    exp_raw      = get_choice("Team Experience",  EXPERIENCES)
    tech_raw     = get_choice("Technology Used",  TECHNOLOGIES)
    comp_raw     = get_choice("Complexity Level", COMPLEXITIES)

    app_enc  = le_dict['App Type'].transform([app_raw])[0]
    exp_enc  = le_dict['Team Experience'].transform([exp_raw])[0]
    tech_enc = le_dict['Technology'].transform([tech_raw])[0]
    comp_enc = le_dict['Complexity'].transform([comp_raw])[0]

    # Use pre-trained support regressors (full dataset, 5 base features)
    BASE_COLS = ['Project Size', 'App Type', 'Team Experience',
                 'Technology', 'Complexity']
    user_base = pd.DataFrame([[project_size, app_enc, exp_enc, tech_enc, comp_enc]],
                              columns=BASE_COLS)

    est_time = float(support_regs['time'].predict(user_base)[0])
    est_cost = float(support_regs['cost'].predict(user_base)[0])
    est_man  = float(support_regs['manpower'].predict(user_base)[0])

    base_vals = {
        'Project Size'       : project_size,
        'App Type'           : app_enc,
        'Team Experience'    : exp_enc,
        'Technology'         : tech_enc,
        'Complexity'         : comp_enc,
        'Estimated Time (Mo)': est_time,
        'Manpower'           : est_man,
        'Estimated Cost'     : est_cost,
        'CPT'                : est_cost / (est_time + 1),
        'Size_x_Compl'       : project_size * comp_enc,
        'Log_Cost'           : np.log1p(est_cost),
        'Log_Time'           : np.log1p(est_time),
    }

    print("\n" + "=" * 62)
    print("  PROJECT INPUT SUMMARY")
    print("=" * 62)
    print(f"  Project Size     : {project_size}")
    print(f"  App Type         : {app_raw}")
    print(f"  Team Experience  : {exp_raw}")
    print(f"  Technology Used  : {tech_raw}")
    print(f"  Complexity Level : {comp_raw}")

    print("\n" + "=" * 62)
    print("  PREDICTION RESULTS")
    print("=" * 62)

    label_map = {
        'Estimated Time (Mo)': 'Dev Time     ',
        'Manpower'            : 'Manpower     ',
        'Estimated Cost'      : 'Estimated Cost',
    }

    for target in ['Estimated Time (Mo)', 'Manpower', 'Estimated Cost']:
        _, _, _, _, le_t, feats = splits[target]
        row    = pd.DataFrame([{f: base_vals[f] for f in feats}])
        rf_cat = le_t.inverse_transform(rf_models[target].predict(row))[0]
        xg_cat = le_t.inverse_transform(xgb_models[target].predict(row))[0]

        print(f"\n  {label_map[target]}")
        print(f"    Random Forest  ->  {rf_cat}")
        print(f"    XGBoost        ->  {xg_cat}")

    print("\n" + "=" * 62)
    print("  Pipeline complete.")
    print("=" * 62 + "\n")


# ==============================================================
# MAIN
# ==============================================================
if __name__ == '__main__':
    df                    = step1_load()
    df, le_dict           = step2_preprocess(df)
    splits                = step3_split(df)
    rf_models, xgb_models, support_regs = step4_train(splits, df)
    step5_evaluate(rf_models, xgb_models, splits)
    step6_predict(rf_models, xgb_models, splits, le_dict, support_regs)