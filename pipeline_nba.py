import matplotlib
matplotlib.use("Agg")  # Evita que macOS intente abrir ventanas de Python

import warnings
warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")
warnings.filterwarnings("ignore", message=".*Inferred schema contains integer column.*")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
import shap

#Queremos que a la hora de entrenar se
#mida con lo de su temporada/juego y a la hora de probar ver si puede generalizar
#asi que usamos validacion por grupo.
#https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score, adjusted_rand_score, silhouette_score
from xgboost import XGBClassifier


# ==========================================
# CONFIGURACION Y MLFLOW
# ==========================================
DATA_DIR = Path("/Users/pigrux/nba/NBA_Shots_04_25")
OUT_DIR = Path("salidas_proyecto")
OUT_DIR.mkdir(exist_ok=True)

MLFLOW_DIR = Path.home() / "mlflow_nba"
MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DIR / 'mlflow.db'}")

EXP_NAME = "nba-tiros-generaciones"
if mlflow.get_experiment_by_name(EXP_NAME) is None:
    mlflow.create_experiment(EXP_NAME, artifact_location=(MLFLOW_DIR / "artifacts").as_uri())
mlflow.set_experiment(EXP_NAME)

GENERACIONES = {
    "gen1_2005_2007": [2005, 2006, 2007],
    "gen2_2015_2017": [2015, 2016, 2017],
    "gen3_2022_2024": [2022, 2023, 2024],
}
JEFE_FINAL = [2025]  # Temporada 2024-25

NUM_COLS = ["SHOT_DISTANCE", "ANGLE_ABS", "SEC_LEFT_Q"]
# Se excluye POSITION_GROUP, no existe en 2024-25, schema drift
CAT_COLS = ["BASIC_ZONE", "ACTION_FAMILY", "PERIOD_CAT"]
FEATURES = NUM_COLS + CAT_COLS


# ==========================================
# CARGA Y FEATURE ENGINEERING
# ==========================================
def familia_tiro(a: str) -> str:
    """Agrupa ACTION_TYPE en familias consistentes entre eras.
    - 'tip'/'putback' se evalúan antes que 'dunk'/'layup' para evitar drift
      taxonómico (en eras recientes la NBA renombró 'Tip Shot' a 'Tip Layup/Dunk').
    - 'bank' se incluye en 'Jump' porque a partir de gen2 dejó de llevar la palabra 'jump'.
    """
    a = str(a).lower()
    if "tip" in a or "putback" in a: return "Tip"
    if "dunk" in a: return "Dunk"
    if "layup" in a or "finger roll" in a: return "Layup"
    if "hook" in a: return "Hook"
    if any(k in a for k in ("jump", "fadeaway", "pullup", "step back", "bank")): return "Jump"
    return "Other"

def cargar_datos(years: list[int], sample_frac: float = 0.10, seed: int = 42) -> pd.DataFrame:
    dfs = [pd.read_csv(DATA_DIR / f"NBA_{y}_Shots.csv") for y in years]
    df = pd.concat(dfs, ignore_index=True)

    if sample_frac < 1.0:
        rng = np.random.default_rng(seed)
        juegos = df["GAME_ID"].unique()
        elegidos = rng.choice(juegos, size=int(len(juegos) * sample_frac), replace=False)
        df = df[df["GAME_ID"].isin(elegidos)].copy()

    AROX, AROY = 0.0, 5.25
    df["ANGLE"] = np.degrees(np.arctan2(df["LOC_X"] - AROX, df["LOC_Y"] - AROY))
    df["ANGLE_ABS"] = df["ANGLE"].abs()
    df["SEC_LEFT_Q"] = df["MINS_LEFT"] * 60 + df["SECS_LEFT"]
    df["PERIOD_CAT"] = df["QUARTER"].clip(upper=5).astype(str)
    df["ACTION_FAMILY"] = df["ACTION_TYPE"].map(familia_tiro)
    df["SHOT_MADE"] = df["SHOT_MADE"].astype(int)
    return df

def crear_preprocesador():
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.005, sparse_output=False), CAT_COLS),
    ])

# ==========================================
# ANÁLISIS DE DATA DRIFT Y LABEL DRIFT
# ==========================================
def analizar_drift_datos_y_etiquetas(datasets: dict[str, pd.DataFrame]):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for nombre, df in datasets.items():
        axes[0].hist(df["SHOT_DISTANCE"].clip(upper=35), bins=35, density=True, histtype="step", linewidth=2, label=nombre)
    axes[0].set_title("Data Drift P(X): Distancia de tiro por era")
    axes[0].set_xlabel("Distancia (pies)")
    axes[0].set_ylabel("Densidad")
    axes[0].legend()

    nombres = list(datasets.keys())
    tasas = [datasets[n]["SHOT_MADE"].mean() for n in nombres]
    axes[1].bar(nombres, tasas, color=["#4c72b0", "#55a868", "#c44e52", "#8172b2"])
    axes[1].set_ylim(0.40, 0.52)
    axes[1].set_title("Label Drift P(y): Tasa global de acierto (FG%)")
    axes[1].set_ylabel("Proporción de tiros encestados")
    for i, v in enumerate(tasas):
        axes[1].text(i, v + 0.003, f"{v:.3%}", ha="center")

    plt.tight_layout()
    ruta_drift = OUT_DIR / "data_y_label_drift.png"
    plt.savefig(ruta_drift, dpi=150)
    plt.close()

    with mlflow.start_run(run_name="analisis_drift_global"):
        mlflow.log_artifact(str(ruta_drift))
        for n, t in zip(nombres, tasas):
            mlflow.log_metric(f"fg_pct_{n}", t)


# ==========================================
# NO SUPERVISADO: PCA + K-MEANS
# ==========================================
def analizar_pca_kmeans(datasets: dict[str, pd.DataFrame]):
    bloques = []
    for era, df in datasets.items():
        tmp = df[["SEASON_1", "TEAM_NAME", "BASIC_ZONE"]].copy()
        tmp["ERA"] = era
        bloques.append(tmp)
    todo = pd.concat(bloques, ignore_index=True)

    perfiles = (
        todo.groupby(["ERA", "SEASON_1", "TEAM_NAME"])["BASIC_ZONE"]
        .value_counts(normalize=True)
        .unstack(fill_value=0.0)
    )
    meta = perfiles.index.to_frame(index=False)

    X_scaled = StandardScaler().fit_transform(perfiles.values)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)

    # Orientar PC1 cronológicamente (gen1 a la izquierda -> 2025 a la derecha)
    if coords[meta["ERA"] == "gen1_2005_2007", 0].mean() > coords[meta["ERA"] == "jefe_final_2025", 0].mean():
        coords[:, 0] *= -1
        pca.components_[0] *= -1

    km = KMeans(n_clusters=3, random_state=42, n_init="auto")
    clusters = km.fit_predict(X_scaled)

    # Renumerar clusters de izquierda a derecha según su centroide en PC1
    orden = np.argsort([coords[clusters == c, 0].mean() for c in range(3)])
    mapa = {viejo: nuevo for nuevo, viejo in enumerate(orden)}
    clusters = np.array([mapa[c] for c in clusters])

    # --- Cargas de PCA, Crosstab, ARI y Silhouette ---
    cargas = pd.DataFrame(pca.components_[:2].T, index=perfiles.columns, columns=["PC1", "PC2"]).sort_values("PC1")
    ct = pd.crosstab(clusters, meta["ERA"])
    ari = float(adjusted_rand_score(meta["ERA"], clusters))
    silhouettes = {
        k: float(silhouette_score(X_scaled, KMeans(n_clusters=k, random_state=42, n_init="auto").fit_predict(X_scaled)))
        for k in range(2, 7)
    }

    print("\n=== CARGAS PCA (ordenadas por PC1) ===")
    print(cargas.round(3))
    print("\n=== CROSSTAB CLUSTERS vs ERA ===")
    print(ct)
    print(f"\nARI (clusters vs era): {ari:.4f}")
    print("Silhouette por k:", {k: round(v, 4) for k, v in silhouettes.items()})

    # --- Desglose de equipos por era (pioneros y rezagados) ---
    meta_res = pd.concat(
        [
            meta.assign(cluster=clusters, pc1=coords[:, 0], pc2=coords[:, 1]),
            perfiles.reset_index(drop=True).round(4),
        ],
        axis=1,
    )

    esperado = {
        "gen1_2005_2007": 0,
        "gen2_2015_2017": 1,
        "gen3_2022_2024": 2,
        "jefe_final_2025": 2,
    }

    for era, c_esp in esperado.items():
        sub = meta_res[meta_res["ERA"] == era].sort_values("pc1", ascending=False)
        if sub.empty:
            continue

        print(f"\n=== {era} (cluster esperado: {c_esp}) ===")
        print("  Top 3 más modernos (mayor PC1):")
        print(sub.head(3)[["SEASON_1", "TEAM_NAME", "cluster", "pc1"]].to_string(index=False))
        print("  Top 3 más clásicos (menor PC1):")
        print(sub.tail(3)[["SEASON_1", "TEAM_NAME", "cluster", "pc1"]].to_string(index=False))

    ruta_cargas = OUT_DIR / "pca_cargas.csv"
    ruta_ct = OUT_DIR / "kmeans_crosstab_era.csv"


# ==========================================
# 5. ENTRENAMIENTO, BASELINE Y MLFLOW
# ==========================================
def obtener_modelos():
    stack = StackingClassifier(
        estimators=[
            ("log", LogisticRegression(max_iter=1000)),
            ("rf", RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                max_features=0.5,
                min_samples_leaf=150,
                random_state=42,
                n_jobs=-1,
            )),
            ("xgb", XGBClassifier(
                n_estimators=300,
                learning_rate=0.02,
                max_depth=4,
                min_child_weight=60,
                reg_lambda=10.0,
                gamma=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                n_jobs=-1,
                random_state=42,
            )),
        ],
        final_estimator=LogisticRegression(max_iter=1000),
        stack_method="predict_proba",
        cv=3,
        n_jobs=-1,
    )

    return {
        "baseline_dummy": DummyClassifier(strategy="prior"),
        "logistica":Pipeline([("pre", crear_preprocesador()), ("clf", LogisticRegression(max_iter=1000))]),
        "logistica_poly": Pipeline([
            ("pre", Pipeline([
                ("base", crear_preprocesador()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ])),
            ("clf", LogisticRegression(max_iter=1000)),
        ]),
        "baseline_tree_d5": Pipeline([("pre", crear_preprocesador()), ("clf", DecisionTreeClassifier(max_depth=5, min_samples_leaf=500, random_state=42))]),
        "rf": Pipeline([("pre", crear_preprocesador()), ("clf", RandomForestClassifier(max_depth=10, n_estimators=200, max_features=0.5, min_samples_leaf=150, n_jobs=-1, random_state=42))]),
        "xgboost": Pipeline([
        ("pre", crear_preprocesador()),
        ("clf", XGBClassifier(
            n_estimators=300,
            learning_rate=0.02,
            max_depth=4,
            min_child_weight=60,
            reg_lambda=10.0,
            gamma=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=42,
        )),]),
        "mlp": Pipeline([("pre", crear_preprocesador()), ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.01, early_stopping=True, max_iter=100, random_state=42))]),
        "stacking": Pipeline([("pre", crear_preprocesador()), ("clf", stack)]),
    }

def bootstrap_diff(y, p_a, p_b, juegos, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    idx_por_juego = pd.Series(juegos).groupby(juegos).indices
    ids = list(idx_por_juego)
    difs = []
    for _ in range(n):
        idx = np.concatenate([idx_por_juego[g] for g in rng.choice(ids, size=len(ids), replace=True)])
        difs.append(log_loss(y[idx], p_a[idx]) - log_loss(y[idx], p_b[idx]))
    return np.percentile(difs, [2.5, 50, 97.5])

def importancia_por_variable(sv, feat_names, originales):
    vals = sv.values if hasattr(sv, "values") else np.asarray(sv)
    df_sv = pd.DataFrame(vals, columns=feat_names)
    grupo = {f: next(o for o in originales if f.split("__", 1)[1].startswith(o)) for f in feat_names}
    return df_sv.T.groupby(grupo).sum().T.abs().mean()

def guardar_dependence_plot(shap_values, X_plot, X_sample, feat_names, gen_name, out_dir,
                            feature="SHOT_DISTANCE", xlim=(0, 35), ylim=(-0.35, 0.35)):
    vals = shap_values.values if hasattr(shap_values, "values") else np.asarray(shap_values)
    X_arr = X_plot.toarray() if hasattr(X_plot, "toarray") else np.asarray(X_plot)
    df_trans = pd.DataFrame(X_arr, columns=feat_names)

    col_exacta = next(f for f in feat_names if f.split("__", 1)[1] == feature)
    df_trans[col_exacta] = X_sample[feature].iloc[:len(vals)].values  # pies reales en eje X

    fig, ax = plt.subplots(figsize=(7, 5))
    shap.dependence_plot(
        col_exacta,
        vals,
        df_trans,
        interaction_index="auto",
        ax=ax,
        show=False,
    )
    ax.set_title(f"Dependence Plot: {feature} ({gen_name})")
    ax.set_ylabel("Impacto SHAP en P(encestar)")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    plt.tight_layout()

    ruta_png = out_dir / f"shap_dependence_{feature}_{gen_name}.png"
    plt.savefig(ruta_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return ruta_png


def guardar_waterfall_tiro(pipe, tiro_df, fondo_trans, gen_name, out_dir, etiqueta="midrange_2025"):
    pre = pipe.named_steps["pre"]
    clf = pipe.named_steps["clf"]
    feat_names = list(pre.get_feature_names_out())

    X_tiro = pre.transform(tiro_df)
    X_tiro_arr = X_tiro.toarray() if hasattr(X_tiro, "toarray") else np.asarray(X_tiro)
    fondo_arr = fondo_trans.toarray() if hasattr(fondo_trans, "toarray") else np.asarray(fondo_trans)

    explainer = shap.Explainer(lambda x: clf.predict_proba(x)[:, 1], fondo_arr)
    exp = explainer(X_tiro_arr)[0]
    exp.feature_names = feat_names

    plt.figure(figsize=(8, 5))
    shap.plots.waterfall(exp, max_display=10, show=False)
    plt.title(f"Waterfall ({gen_name}) - {etiqueta}")
    plt.tight_layout()

    ruta_png = out_dir / f"shap_waterfall_{etiqueta}_{gen_name}.png"
    plt.savefig(ruta_png, dpi=150, bbox_inches="tight")
    plt.close()
    return ruta_png

def guardar_arbol(X, y, gen_name, out_dir=OUT_DIR):
    # Mismo árbol que baseline_tree_d5, pero sin escalar los numéricos:
    # al árbol no le afecta la escala y así los cortes quedan en pies y segundos reales.
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.005, sparse_output=False), CAT_COLS)],
        remainder="passthrough",
    )
    pipe = Pipeline([
        ("pre", pre),
        ("clf", DecisionTreeClassifier(max_depth=5, min_samples_leaf=500, random_state=42)),
    ]).fit(X, y)

    fig = plt.figure(figsize=(40, 15))
    plot_tree(pipe["clf"], feature_names=pipe["pre"].get_feature_names_out(),
              class_names=["Falla", "Entra"], proportion=True, filled=True, impurity=False, fontsize=8)
    plt.title(f"Árbol de decisión (profundidad 5) - {gen_name}", fontsize=20)
    ruta = out_dir / f"arbol_{gen_name}.png"
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return ruta

def main():
    print("Cargando datasets...")
    datasets = {gen: cargar_datos(years, sample_frac=0.10) for gen, years in GENERACIONES.items()}
    df_boss = cargar_datos(JEFE_FINAL, sample_frac=0.20)
    datasets["jefe_final_2025"] = df_boss

    print("Generando gráficas de Data Drift y Label Drift...")
    analizar_drift_datos_y_etiquetas(datasets)

    print("Generando análisis PCA + K-Means de perfiles ofensivos...")
    analizar_pca_kmeans(datasets)

    cv = GroupKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {"logloss": "neg_log_loss", "brier": "neg_brier_score", "auc": "roc_auc"}
    resultados_boss = []
    probs_boss_por_gen = {}
    shap_por_gen = {}

    tiro_ejemplo = df_boss[df_boss["BASIC_ZONE"] == "Mid-Range"].iloc[[0]][FEATURES]
    ds_boss = mlflow.data.from_pandas(
        df_boss[FEATURES + ["SHOT_MADE"]],
        name="nba_2024_2025_boss",
        targets="SHOT_MADE",
    )
    for gen_name in GENERACIONES.keys():
        df = datasets[gen_name]
        X, y, grupos = df[FEATURES], df["SHOT_MADE"], df["GAME_ID"]
        print(f"\n--- Entrenando {gen_name} (n={len(df)}) ---")

        mejor_ll = float("inf")
        mejor_modelo_nombre = None
        mejor_pipe = None

        guardar_arbol(X, y, gen_name)

        for mod_name, pipe in obtener_modelos().items():
            r = cross_validate(pipe, X, y, groups=grupos, cv=cv, scoring=scoring, n_jobs=-1)
            ll = -r["test_logloss"].mean()
            brier = -r["test_brier"].mean()
            auc = r["test_auc"].mean()

            with mlflow.start_run(run_name=f"{gen_name}__{mod_name}"):
                clf = pipe.named_steps["clf"] if isinstance(pipe, Pipeline) else pipe
                hiperparams = {
                    f"hp_{k}": v
                    for k, v in clf.get_params(deep=False).items()
                    if isinstance(v, (int, float, str, bool, tuple)) or v is None
                }
                mlflow.log_params({
                    "generacion": gen_name,
                    "modelo": mod_name,
                    "n_muestras": len(df),
                    "features": ",".join(FEATURES),
                    "dataset_version": "v2_no_pos_group",
                    **hiperparams,
                })
                mlflow.log_metrics({"cv_logloss": ll, "cv_brier": brier, "cv_auc": auc})

            print(f"  {mod_name:18s} | logloss={ll:.4f} | brier={brier:.4f} | auc={auc:.4f}")

            if ll < mejor_ll and not mod_name.startswith("baseline"):
                mejor_ll = ll
                mejor_modelo_nombre = mod_name
                mejor_pipe = pipe

        mejor_pipe.fit(X, y)

        # ==========================================
        # CONCEPT DRIFT (Evaluación vs Jefe Final 2024-25)
        # ==========================================
        X_boss, y_boss = df_boss[FEATURES], df_boss["SHOT_MADE"]
        probs_boss = mejor_pipe.predict_proba(X_boss)[:, 1]
        probs_boss_por_gen[gen_name] = probs_boss

        ll_boss = log_loss(y_boss, probs_boss)
        brier_boss = brier_score_loss(y_boss, probs_boss)
        auc_boss = roc_auc_score(y_boss, probs_boss)

        resultados_boss.append({
            "generacion": gen_name,
            "modelo": mejor_modelo_nombre,
            "boss_logloss": ll_boss,
            "boss_brier": brier_boss,
            "boss_auc": auc_boss,
        })

        with mlflow.start_run(run_name=f"CAMPEON_{gen_name}_vs_2025"):
            mlflow.set_tags({
                "rol": "campeon",
                "generacion": gen_name,
                "modelo_campeon": mejor_modelo_nombre,
                "evaluacion": "concept_drift_2025",
            })

            ds_train = mlflow.data.from_pandas(
                df[FEATURES + ["SHOT_MADE"]],
                name=f"nba_{gen_name}",
                targets="SHOT_MADE",
            )
            mlflow.log_input(ds_train, context="training")
            mlflow.log_input(ds_boss, context="evaluation_concept_drift")

            mlflow.log_params({"generacion": gen_name, "modelo_campeon": mejor_modelo_nombre})
            mlflow.log_metrics({"boss_logloss": ll_boss, "boss_brier": brier_boss, "boss_auc": auc_boss})

            signature = infer_signature(X.head(5), mejor_pipe.predict_proba(X.head(5)))
            mlflow.sklearn.log_model(
                mejor_pipe,
                name="model",
                signature=signature,
                input_example=X.head(3),
                skops_trusted_types=[
                    "xgboost.core.Booster",
                    "xgboost.sklearn.XGBClassifier",
                    "sklearn.tree._tree.Tree",
                    "sklearn.utils._bunch.Bunch",
                ],
                pip_requirements=["scikit-learn", "xgboost", "pandas", "numpy"],
            )

            # ===========================================
            # EXPLICABILIDAD (SHAP en escala de probabilidad)
            # ==========================================
            X_sample = X.sample(min(1000, len(X)), random_state=42)
            pre = mejor_pipe.named_steps["pre"]
            clf = mejor_pipe.named_steps["clf"]
            X_trans = pre.transform(X_sample)
            feat_names = pre.get_feature_names_out()
            fondo = shap.sample(X_trans, 100, random_state=42)

            if mejor_modelo_nombre in ("xgboost", "rf"):
                explainer = shap.TreeExplainer(clf, data=fondo, model_output="probability")
                X_plot = X_trans
                sv = explainer.shap_values(X_plot)
                #shap < 0.45 vs >= 0.45, rf los primeros dos, el tercero lo que regresa xgboost
                if isinstance(sv, list):
                    shap_values = sv[1]
                elif sv.ndim == 3:
                    shap_values = sv[:, :, 1]
                else:
                    shap_values = sv
            else:
                explainer = shap.Explainer(lambda x: clf.predict_proba(x)[:, 1], fondo)
                X_plot = X_trans[:200]#ahorra costo de tiempo asi que tomamos 200 en vez de 1000
                shap_values = explainer(X_plot)

            shap_por_gen[gen_name] = importancia_por_variable(shap_values, feat_names, FEATURES)

            plt.figure()
            shap.summary_plot(shap_values, X_plot, feature_names=feat_names, show=False, max_display=10, rng=np.random.default_rng(42))
            plt.title(f"SHAP (Probabilidad) - {gen_name} ({mejor_modelo_nombre})")
            plt.xlabel("Impacto SHAP en P(encestar)")
            ruta_shap = OUT_DIR / f"shap_{gen_name}.png"
            plt.tight_layout()
            plt.savefig(ruta_shap, dpi=150)
            plt.close()
            mlflow.log_artifact(str(ruta_shap))

            ruta_dep = guardar_dependence_plot(
                shap_values=shap_values,
                X_plot=X_plot,
                X_sample=X_sample,
                feat_names=feat_names,
                gen_name=gen_name,
                out_dir=OUT_DIR,
                feature="SHOT_DISTANCE",
                xlim=(0, 35),
                ylim=(-0.35, 0.35),
            )
            mlflow.log_artifact(str(ruta_dep), artifact_path="shap")

            ruta_wf = guardar_waterfall_tiro(
                pipe=mejor_pipe,
                tiro_df=tiro_ejemplo,
                fondo_trans=fondo,
                gen_name=gen_name,
                out_dir=OUT_DIR,
                etiqueta="midrange_2025",
            )
            mlflow.log_artifact(str(ruta_wf), artifact_path="shap")

        # ==========================================
        # EXPORTAR ARCHIVO BATCH PARA GODOT
        # ==========================================
        export_df = df_boss[["LOC_X", "LOC_Y", "SHOT_DISTANCE", "BASIC_ZONE", "ACTION_FAMILY", "SHOT_MADE"]].copy()
        export_df["PROB_ACIERTO"] = probs_boss
        export_df = export_df.sample(min(500, len(export_df)), random_state=42)
        export_df.to_csv(OUT_DIR / f"godot_batch_{gen_name}.csv", index=False)

    # ==========================================
    # RESUMEN CONCEPT DRIFT, DUMMY, BOOTSTRAP Y SHAP COMPARATIVO
    # Asegurar que no tuvimos suerte de forma estadistica.
    # ==========================================
    y_boss_np = df_boss["SHOT_MADE"].to_numpy()
    juegos_boss_np = df_boss["GAME_ID"].to_numpy()
    ll_dummy_boss = log_loss(y_boss_np, np.full_like(y_boss_np, y_boss_np.mean(), dtype=float))

    ci_g1_g3 = bootstrap_diff(
        y_boss_np,
        probs_boss_por_gen["gen1_2005_2007"],
        probs_boss_por_gen["gen3_2022_2024"],
        juegos_boss_np,
    )
    ci_g2_g3 = bootstrap_diff(
        y_boss_np,
        probs_boss_por_gen["gen2_2015_2017"],
        probs_boss_por_gen["gen3_2022_2024"],
        juegos_boss_np,
    )

    print(f"\nDummy 2024-25 Log-Loss: {ll_dummy_boss:.4f}")
    print(f"Bootstrap ΔLogLoss (gen1 - gen3) IC 95%: [{ci_g1_g3[0]:.4f}, {ci_g1_g3[2]:.4f}] (mediana={ci_g1_g3[1]:.4f})")
    print(f"Bootstrap ΔLogLoss (gen2 - gen3) IC 95%: [{ci_g2_g3[0]:.4f}, {ci_g2_g3[2]:.4f}] (mediana={ci_g2_g3[1]:.4f})")

    df_res = pd.DataFrame(resultados_boss)
    df_res.to_csv(OUT_DIR / "concept_drift_vs_2025.csv", index=False)

    plt.figure(figsize=(8, 4.5))
    plt.plot(df_res["generacion"], df_res["boss_logloss"], marker="o", linewidth=2, label="Modelo campeón por era")
    plt.axhline(ll_dummy_boss, color="red", linestyle="--", linewidth=1.5, label=f"Dummy 2024-25 ({ll_dummy_boss:.4f})")
    plt.title("Concept Drift P(y|X): Log-Loss evaluado en Temporada 2024-25")
    plt.ylabel("Log-Loss (menor es mejor)")
    plt.ylim(df_res["boss_logloss"].min() - 0.005, ll_dummy_boss + 0.005)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    ruta_cd = OUT_DIR / "concept_drift_2025.png"
    plt.tight_layout()
    plt.savefig(ruta_cd, dpi=150)
    plt.close()

    df_shap_imp = pd.DataFrame(shap_por_gen)
    ax = df_shap_imp.plot(kind="bar", figsize=(9, 4.5))
    ax.set_title("Importancia SHAP agrupada por variable original (escala de probabilidad)")
    ax.set_ylabel("Media de |SHAP| en P(encestar)")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    ruta_shap_comp = OUT_DIR / "shap_comparativa_generaciones.png"
    plt.savefig(ruta_shap_comp, dpi=150)
    plt.close()

    with mlflow.start_run(run_name="resumen_concept_drift_2025"):
        mlflow.log_metrics({
            "dummy_boss_logloss": ll_dummy_boss,
            "boot_g1_g3_low": float(ci_g1_g3[0]),
            "boot_g1_g3_med": float(ci_g1_g3[1]),
            "boot_g1_g3_high": float(ci_g1_g3[2]),
            "boot_g2_g3_low": float(ci_g2_g3[0]),
            "boot_g2_g3_med": float(ci_g2_g3[1]),
            "boot_g2_g3_high": float(ci_g2_g3[2]),
        })
        mlflow.log_artifact(str(ruta_cd))
        mlflow.log_artifact(str(OUT_DIR / "concept_drift_vs_2025.csv"))
        mlflow.log_artifact(str(ruta_shap_comp))

    print("\n¡Listo! Revisa 'salidas_proyecto/' y abre MLflow UI.")

if __name__ == "__main__":
    main()


